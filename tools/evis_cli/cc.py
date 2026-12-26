"""evis-cc and evis-c++: clang 23 in the place of CC and CXX.

Whatever is not one C or C++ file compiled to an object with -O2 or -O3 goes to clang with the very same arguments: links, -O0, -Os, -E, -M, -S,
-flto, several files, and every option that is not in `KNOWN`, because nobody here can say what it means for the second half of the pipeline.

For the rest evis looks for loops with libevis.so if it is built. If no kernel and no guard goes in, the object is the one that clang makes, from the very same arguments.

The front end of clang runs once for each file (class Once). It writes the IR, the dependency file and its warnings. From that IR clang makes the object for the case that nothing is
replaced, while `opt` runs for the survey. If anything could come out differently that way, clang compiles the file from the start with the user's arguments: when the second half of the
compiler has something to say, or when an option or the name of the file asks for it.

C does not say that two buffers are apart, so with libevis.so a file is looked at more than once. The first look drafts a test in front of every loop that reads a
length or a pointer from memory in each turn, and tools/pare_clang/apart_guard.py proves the drafts. The second look is at the code with the proved tests in it, and
shows which of them are worth their price, a call and a few comparisons each time the loop begins: see `useful`. If one is not, it goes, and there is one more look
at the code without it, since the kernels of all engines are chosen, and proved, for the very code that is compiled in the end.

    EVIS_CLANG   the folder of clang and clang++, else ~/.cache/pare-clang/clang-23.1.0/bin, else the ones in PATH
    EVIS_CLANG_GUARD_ALL=1   drafts also for loops that read neither a length nor a pointer from memory. LLVM makes a test of its own for those
    EVIS_SINGLE_FRONTEND   0: clang compiles every file as a whole first, and then its front end runs once more for evis. The objects are the same, and it takes longer
    EVIS_PIPELINE_HOOK   where in LLVM's pipeline the loops are described and replaced: optimizer_early, or vectorizer_start, right in front of the vectorizer
"""
import contextlib
import dataclasses
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from evis_cli import driver

SOURCES = {".c": "c", ".cc": "c++", ".cpp": "c++", ".cxx": "c++", ".C": "c++", ".c++": "c++"}
WITH_VALUE = {"-I", "-isystem", "-iquote", "-idirafter", "-include", "-imacros", "-D", "-U", "--sysroot", "-isysroot"}  # the value may be the next word
DEPENDENCIES = {"-MD": 0, "-MMD": 0, "-MP": 0, "-MF": 1, "-MT": 1, "-MQ": 1, "-MJ": 1}  # extra files that clang writes while it compiles
EARLY, LATE = "optimizer_early", "vectorizer_start"  # EVIS_PIPELINE_HOOK
LATE_FOR = {"c++"}  # languages that get the second one if nobody says anything. For C it changes no object of evis_bench/train_cc.py, and costs one more look per file
KNOWN = re.compile(
    r"-I.+|-D.+|-U.+|-isystem.+|-iquote.+|--sysroot=.+|-std=.+|-stdlib=.+|-W(?!l,|a,|p,).*|-w|-pedantic(-errors)?|-pipe|-pthread|-ansi"
    r"|-f(no-)?(PIC|pic|PIE|pie|strict-aliasing|exceptions|rtti|math-errno|common|function-sections|data-sections|wrapv|unwind-tables|asynchronous-unwind-tables|builtin"
    r"|threadsafe-statics|omit-frame-pointer|color-diagnostics|diagnostics-color|char8_t|signed-char|unsigned-char|vectorize|slp-vectorize|unroll-loops)|-fvisibility=.+|-fvisibility-inlines-hidden|-fdiagnostics-color=.+|-g0"
    r"|-m(no-)?(mmx|sse|sse2|sse3|ssse3|sse4|sse4\.1|sse4\.2|avx|avx2|fma|bmi|bmi2|adx|crc32|popcnt|lzcnt|movbe|aes|pclmul|vpclmulqdq|gfni|f16c)|-m64|-m(arch|tune|cpu)=.+|-nostdinc(\+\+)?")


def clang(cxx):
    name, cached = "clang++" if cxx else "clang", Path(os.environ.get("PARE_CLANG_CACHE") or Path.home() / ".cache/pare-clang") / "clang-23.1.0/bin"
    if folder := os.environ.get("EVIS_CLANG"):
        return str(Path(folder) / name)
    return str(cached / name) if (cached / name).exists() else shutil.which(name)


def job(args, cxx=False):
    """((source, object, flags for the pipeline, level), None) or (None, why clang gets this alone)"""
    out, flags, sources, level, compiles, it = None, [], [], "0", False, iter(args)
    for a in it:
        if a == "-c":
            compiles = True
        elif a == "-o":
            out = next(it, None)
        elif a.startswith("-o"):
            out = a[2:]
        elif a in DEPENDENCIES:
            if DEPENDENCIES[a]:
                next(it, None)
        elif re.match(r"-M[FTQJ].", a):
            pass
        elif a in ("-O", "-O1", "-O2", "-O3", "-O0", "-Os", "-Oz", "-Og", "-Ofast"):
            level = a[2:] or "1"
        elif a in WITH_VALUE:
            flags += [a, next(it, "")]
        elif not a.startswith("-") and a != "-":
            sources.append(a)
        elif KNOWN.fullmatch(a):
            flags.append(a)
        else:
            return None, f"the option {a}"
    if not compiles:
        return None, "no -c: a link"
    if len(sources) != 1:
        return None, f"{len(sources)} files"
    if level not in ("2", "3"):
        return None, f"-O{level}"
    source = Path(sources[0])
    language = SOURCES.get(source.suffix)
    if language is None:
        return None, "not known as C or C++ by its name"
    if cxx and language == "c":
        return None, "a C file that is compiled as C++"
    return (source, Path(out) if out else Path(source.stem + ".o"), flags, level), None


def hook_for(source):
    want = os.environ.get("EVIS_PIPELINE_HOOK") or (LATE if SOURCES.get(Path(source).suffix) in LATE_FOR else EARLY)
    if want not in (EARLY, LATE):
        raise driver.Failed(f"EVIS_PIPELINE_HOOK={want}: {EARLY} or {LATE}")
    return want


class Stop(Exception):
    """clang itself ends with this status. There is nothing for evis to do."""


class Once:
    """One run of clang's front end for one file, and the object of a file that stays as it is.

    raw.ll is what `old.raw` writes, letter by letter: all surveys, plans and fingerprints are about it. The object comes from the same clang with the same options, which reads raw.ll and
    goes on with its first pass. What `opt` made of raw.ll is of no use for that: it belongs to the LLVM of rustc, which has a few passes that decide otherwise."""
    # Options for the front end and the preprocessor. What is left of a command line without them is for the code generator
    FRONT = re.compile(r"-I.*|-D.*|-U.*|-isystem.*|-iquote.*|-idirafter.*|-include.*|-imacros.*|--sysroot.*|-isysroot.*|-std=.*|-stdlib=.*|-W.*|-w|-pedantic(-errors)?|-ansi|-nostdinc(\+\+)?|-M.*")
    # Attributes for messages of the code generator: __attribute__((warning)), also in the headers of glibc with _FORTIFY_SOURCE, and -Wframe-larger-than
    LATER = (b'"dontcall-', b'"warn-stack-size"')

    def __init__(self, compiler, argv, source, out):
        self.compiler, self.argv, self.source, self.out = compiler, argv, source, out
        self.groups, self.given = self.split()
        self.said = None  # what the front end said, until it is printed
        self.done = None  # exit status of clang if it has compiled the file as a whole
        self.raw = self.running = None
        self.near = out.with_name(f".{out.name}.evis-{os.getpid()}")

    @classmethod
    def fit(cls, compiler, argv, cxx, source, out):
        """None if clang has to compile this file as a whole in any case"""
        if os.environ.get("EVIS_SINGLE_FRONTEND") == "0" or any(a.startswith("-MJ") for a in argv):
            return None
        usual = Path(os.environ.get("PARE_CLANG_CACHE") or Path.home() / ".cache/pare-clang") / "clang-23.1.0/bin" / ("clang++" if cxx else "clang")
        if Path(compiler) != usual:  # another version of clang may write IR that this `opt` does not read
            return None
        once, full = cls(compiler, argv, source, out), str(source.resolve())
        # The two names stand in raw.ll, where LLVM would write some characters in another way
        if not all(re.fullmatch(r"[\w./+ -]+", x, re.ASCII) for x in (once.given, full)):
            return None
        # `named` would find the name in the code, and that run of the front end would be for nothing
        text = source.read_bytes() if once.given != full and source.exists() else b""
        return None if b"__FILE__" in text or b"assert" in text and "-DNDEBUG" not in argv else once

    def split(self):
        """(the user's arguments without -c, -o and the source, in groups of words that belong together; the source as the user wrote it)"""
        out, given, it = [], "", iter(self.argv)
        for a in it:
            if a == "-o" or a in WITH_VALUE or DEPENDENCIES.get(a):
                group = [a, next(it, "")]
            else:
                group = [a]
            if not a.startswith("-"):
                given = a
            elif a != "-c" and not a.startswith("-o"):
                out.append(group)
        return out, given

    def front(self, work):
        """raw.ll in `work`, and the dependency file. False: that did not work, or raw.ll is not what evis has to see. Then clang has to compile the file as a whole"""
        args, first = [a for g in self.groups for a in g], [g[0] for g in self.groups]
        if any(a in ("-MD", "-MMD") for a in first):  # clang takes both names from the object, and here there is none
            if not any(a.startswith("-MF") for a in first):
                args += ["-MF", str(self.out.with_suffix(".d"))]
            if not any(a.startswith(("-MT", "-MQ")) for a in first):
                args += ["-MQ", str(self.object())]
        colors = ["-fcolor-diagnostics"] if os.isatty(2) and os.environ.get("TERM", "dumb") != "dumb" else []  # a pipe has none, and what comes out of it goes to the terminal
        r = subprocess.run([self.compiler, *colors, *args, "-Xclang", "-target-feature", "-Xclang", "+64bit", "-Xclang", "-disable-llvm-passes",
                            "-Xclang", "-emit-llvm-uselists", "-fno-discard-value-names", "-emit-llvm", "-S", self.given, "-o", str(work / "raw.ll")], stdin=subprocess.DEVNULL, stderr=subprocess.PIPE)
        self.said, self.raw = r.stderr, work / "raw.ll"
        if r.returncode or not self.named(self.raw):
            return False
        text = self.raw.read_bytes()
        if any(x in text for x in self.LATER):
            self.whole()
        return True

    def object(self):
        """The name of the object as the user wrote it"""
        it = iter(self.argv)
        given = [next(it, "") if a == "-o" else a[2:] for a in it if a.startswith("-o")]
        return given[-1] if given else self.out

    def named(self, raw):
        """Is this what `old.raw` would have written? It calls the file by its full name, and evis wants to see that. The program and the messages should have the name that was given."""
        text = raw.read_bytes()
        given, full = self.given, str(self.source.resolve())
        if given == full:
            return True
        head = f"; ModuleID = '{given}'\nsource_filename = \"{given}\"\n".encode()
        if not text.startswith(head) or given.encode() in text[len(head):]:  # __FILE__, and nobody can say here which of the two it should be
            return False
        raw.write_bytes(f"; ModuleID = '{full}'\nsource_filename = \"{full}\"\n".encode() + text[len(head):])
        return True

    def start(self):
        """The object from raw.ll. Two processes at once is one more than there was, so this is for later if somebody counts them: EVIS_WORKERS=1, or a jobserver that has no token"""
        from evis_cli.checkpoint import Tokens
        if os.environ.get("EVIS_WORKERS") == "1" or self.done is not None:
            return
        self.tokens = Tokens()
        if self.tokens.take():
            self.running = self.generate()
        else:
            self.tokens.close()

    def generate(self):
        args = [a for g in self.groups if not self.FRONT.fullmatch(g[0]) for a in g]
        return subprocess.Popen([self.compiler, *args, "-Qunused-arguments", "-c", "-x", "ir", str(self.raw), "-o", str(self.near)], stdin=subprocess.DEVNULL, stderr=subprocess.PIPE)

    def looked(self, words):
        """`opt` is done with the module without a guard, and said this on stderr"""
        if words:
            self.whole()  # it would have said it before the object was there
        else:
            self.speak()

    def speak(self):
        if self.said and self.done is None:
            sys.stderr.buffer.write(self.said)
            sys.stderr.flush()
        self.said = b""

    def whole(self):
        """clang with the user's arguments. It says everything itself"""
        if self.done is None:
            self.stop()
            self.done = subprocess.run([self.compiler, *self.argv]).returncode
        if self.done:
            raise Stop(self.done)

    def unchanged(self):
        """The object of a file in which nothing was replaced. Exit status"""
        try:
            if self.done is None and self.said is not None and (self.running or self.raw.exists()):
                words = (p := self.running or self.generate()).communicate()[1]
                self.stop()
                if p.returncode == 0 and not words:
                    self.speak()
                    os.replace(self.near, self.out)
                    return 0
            self.whole()
        except Stop as e:
            return e.args[0]
        return 0

    def stop(self):
        """The object that was begun is finished, or not needed any more"""
        if self.running is not None:
            if self.running.poll() is None:
                self.running.kill()
                self.running.communicate()
            self.running = None
            self.tokens.close()

    def close(self):
        self.stop()
        with contextlib.suppress(OSError):
            self.near.unlink(missing_ok=True)


def with_libevis(source, flags, level, work, back, once=None):
    """The same pipeline with one plugin. clang from llvm.org is linked statically and loads no plugins, so `opt` and `llc` of the same LLVM do the second half."""
    from evis_opt import arbiter, plan_schema
    from pare_clang import driver as old
    every = {"EVIS_CLANG_GUARD_ALL": "1" if os.environ.get("EVIS_CLANG_GUARD_ALL") == "1" else "0"}  # it decides which loops are drafted, so all steps get the same
    late = {"EVIS_PIPELINE_HOOK": LATE} if hook_for(source) == LATE else {}

    keep = os.environ.get("EVIS_KEEP")

    def opt(out, *, bitcode=False, absolute=False, **env):
        # Preserve use-list order via bitcode on the final llc handoff without enabling -preserve-ll-uselistorder
        # (which alters LLVM's Module::print output and therefore FunctionFingerprint::moduleDigest).
        fmt = ["-preserve-bc-uselistorder"] if bitcode else ["-S"] if out else ["-disable-output"]
        # opt takes the module name from its input argument. Keep the random work directory out of
        # contracts, surveys and proof keys. Only saved guards need the absolute replay spelling.
        raw = work / "raw.ll" if absolute else "raw.ll"
        command = [old.llvm() / "opt", f"-load-pass-plugin={back.so.absolute()}", f"-passes=default<O{level}>", *old.opt_flags(flags, preserve_ll=False), *fmt, raw, *(["-o", out] if out else [])]
        r = subprocess.run([str(x) for x in command], cwd=work, env=driver.clean(**env), capture_output=True, text=True, stdin=subprocess.DEVNULL)
        if r.returncode:
            raise driver.Failed(f"opt with {back.so.name} failed: {r.stderr[-600:]}")
        return r.stderr

    def look(name, guarded=False, **more):
        """A compilation that writes down what the loops do. The folder with `contracts` and `survey`."""
        env = back.survey_env(work / name)
        for p in env.values():
            if isinstance(p, Path):
                p.mkdir(parents=True)
        words = opt(work / f"{name}.ll" if keep or guarded or not once else None, **env, **more)  # `useful` reads the text of a module with guards
        if once and not guarded:
            once.looked(words)
        return work / name

    def planned(found):
        """(the plan that lies in `work`, what the arbiter said)"""
        result = arbiter.arbitrate(found)
        return arbiter.write(work / "evis_plan.json", result, *back.digests(), plan_schema.read_key()), result
    if once:
        once.start()
    else:
        old.raw(source.resolve(), work / "raw.ll", flags, level=level)
    guards, seen = [], None
    if driver.engines() & {"all", "clang_guard"}:
        if once and late and not keep:  # most files get no draft, and then one look is enough for both places
            seen = look("both", EVIS_CLANG_GUARD="draft", **every, **late)
            if drafted(seen):
                seen = None
        if seen is None:
            first = look("draft", EVIS_CLANG_GUARD="draft", **every)  # always described at EARLY: a proof is about the blocks at the place where the drafts are made
            if drafted(first):
                guards = proved_guards(first, work / "drafted")
            elif not late:
                seen = first
    for name in itertools.chain(["survey"], (f"survey{n}" for n in itertools.count(2))):  # each time with fewer guards, so this ends
        if seen is None:
            env = {}
            if guards:
                planned(guards)
                env = {"EVIS_PLAN": work / "evis_plan.json", "EVIS_CLANG_GUARD": "plan", **every}
            seen = look(name, bool(guards), **env, **late)
        found = guards + driver.wanted(back.candidates(seen))
        if not guards:
            break
        why = useful(guards, arbiter.arbitrate(found), work / f"{name}.ll")
        (work / f"{name}.guards.json").write_text(json.dumps(why, indent=1))
        kept = [g for g in guards if why[g.params["id"]].startswith("kept")]
        if len(kept) == len(guards):
            break
        guards, seen = kept, None
    if not found:
        return None
    # A saved plan is replayed with opt /.../raw.ll. Only the guard stage fingerprints the
    # whole printed module (including the ModuleID comment). Ask the plugin for that binding
    # on the same input and check the drafts before emitting the plan used by both llc and replay.
    replay = bool(guards and keep)
    if replay:
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            renv = back.survey_env(Path(tmp))
            for p in renv.values():
                if isinstance(p, Path):
                    p.mkdir(parents=True, exist_ok=True)
            opt(Path(tmp) / "draft.ll", absolute=True, EVIS_CLANG_GUARD="draft", **renv, **every)
            found = replay_guards(work, Path(tmp), guards) + found[len(guards):]
    made, result = planned(found)
    if not plan_schema.entries_of(made):
        return None
    opt(work / "won.bc", bitcode=True, absolute=replay, **back.apply_env(work, result), **every, **late)
    if keep:
        old.run(old.llvm() / "llvm-dis", work / "won.bc", "-o", work / "won.ll")
    return old.llc(work / "won.bc", work / "won.o", flags=flags, level=level, default_function_sections=False), made, back.log(work)


@contextlib.contextmanager
def nameless():
    """For planners that start processes. Such a process first loads the file that Python was started with as a module. For us that is bin/evis-cc, which
    would compile everything once more in each of them. Without a name for the file nothing is loaded, and planners bring along all that they need."""
    main = sys.modules["__main__"].__dict__
    name = main.pop("__file__", None)
    try:
        yield
    finally:
        if name is not None:
            main["__file__"] = name


def replay_guards(work, replay, guards):
    """The same proof for identical drafts, bound to the name the saved plan will see."""
    def draft(folder):
        file, = (folder / "clang_guard").glob("*.json")
        record = json.loads(file.read_text())
        return record.pop("name"), record.pop("module"), record

    def body(folder):
        comment, _, ir = (folder / "draft.ll").read_bytes().partition(b"\n")
        if not comment.startswith(b"; ModuleID = ") or not ir:
            raise driver.Failed("missing module identifier in guard draft")
        return ir

    name, digest, before = draft(work / "draft/survey")
    path, binding, after = draft(replay / "survey" if (replay / "survey/clang_guard").is_dir() else replay)
    if (name != "raw.ll" or path != str(work / name) or before != after or body(work) != body(replay)
            or any(g.ir_fingerprint != digest for g in guards)):
        raise driver.Failed("the saved guard draft differs from the one that was proved")
    return [dataclasses.replace(g, ir_fingerprint=binding) for g in guards]


def drafted(seen):
    """Did the plugin draft a test for a loop? If not, it has changed nothing, and the look at the code was an ordinary one."""
    return any(json.loads(f.read_text(encoding="utf-8")).get("loops") for f in (seen / "survey/clang_guard").glob("*.json"))


# -- is a guard worth it? -----------------------------------------------------------------------------------------------------
# A proved guard is right, and that is no question here. But it costs some comparisons and a call each time the loop begins, and the call stays: nobody may inline the
# copy of the loop. If the copy is no faster than the loop, that is a loss, and inside of another loop a large one.

NAME = r'(?:"[^"\n]*"|[-\w$.]+)'
VECTOR = re.compile(r"<(\d+) x (?:i(\d+)|half|bfloat|(float)|(double|ptr))>")
WRAP32 = re.compile(r"\bzext\s+i32\b[^,\n]*\bto\s+i64\b|\band\s+i64\b[^,\n]*,\s*4294967295\b")


def wrap32_ops(lines):
    """Count 32-bit unsigned index wrap/zero-extend operations in IR lines."""
    return sum(len(WRAP32.findall(x)) for x in lines)


def wide(lines):
    """Is there a vector of 128 bits, or of four elements? One of i1 is only the result of a comparison."""
    for n, bits, single, double in (m.groups() for x in lines for m in VECTOR.finditer(x)):
        size = int(bits) if bits else 32 if single else 64 if double else 16
        if size > 1 and (int(n) >= 4 or int(n) * size >= 128):
            return True
    return False


class Body:
    """One function in the text that `opt` writes: its blocks, and the ways between them. `marked`: numbers of loops with the mark of LLVM's vectorizer"""

    def __init__(self, text, marked):
        self.lines, self.marked, name = {}, marked, ""  # the first block may have no name. No way leads there
        for line in text.splitlines()[1:-1]:
            if m := re.match(rf"({NAME}):", line):
                name = m[1]
            self.lines.setdefault(name, []).append(line)
        self.first = next(iter(self.lines))
        self.to = {b: set(re.findall(rf"\blabel %({NAME})", "\n".join(x))) for b, x in self.lines.items()}
        self.back = {b: {a for a in self.to if b in self.to[a]} for b in self.to}

    @staticmethod
    def reach(ways, start, without):
        """All blocks that one gets to from `start` and never through `without` (block name or set of block names)."""
        stop = without if isinstance(without, (set, frozenset)) else {without}
        seen, todo = set(), [start]
        while todo:
            b = todo.pop()
            if b not in seen and b not in stop:
                seen.add(b)
                todo += ways[b]
        return seen

    def loops(self, blocks):
        """[(its blocks, does it have the mark?)] for the loops that lie completely in `blocks`. A way from b to h closes a loop if there is no way to b but through h."""
        for b in blocks:
            for h in self.to[b] & blocks:
                if b not in self.reach(self.to, self.first, h) and (inside := self.reach(self.back, b, h) | {h}) <= blocks:
                    yield inside, not self.marked.isdisjoint(re.findall(r"!llvm\.loop !(\d+)", "\n".join(self.lines[b])))

    def vectorized(self, blocks):
        """Has LLVM's vectorizer been at a loop in these blocks? It marks the vector loop and the rest of the turns alike, so there have to be vectors as well. If no loop
        is left at all, a short one was unrolled completely, and vectors say enough."""
        found = list(self.loops(blocks))
        return any(marked and wide(x for b in inside for x in self.lines[b]) for inside, marked in found) if found else wide(x for b in blocks for x in self.lines[b])

    def has_memcheck(self):
        """True if LLVM's LoopVectorize had to emit an internal runtime alias/SCEV check inside the fast copy."""
        return any(b.startswith(("vector.memcheck", "vector.scevcheck")) for b in self.lines)

    def pure_vector_copy(self):
        """True if every wide-vector instruction in this copy is only a plain load or store (the vector-loop twin of memcpy/memmove)."""
        vec_lines = [x for b in self.lines for x in self.lines[b] if wide([x])]
        return bool(vec_lines) and all(re.match(r"^\s*(?:%[^\s=]+\s*=\s*load\b|store\b)", x) for x in vec_lines)

    def beside(self, callee):
        """For each call of `callee`, the blocks that only the other answer of its guard leads to: the loop as it was, and what LLVM has made of it. None if there is no
        such test in front of the call."""
        for call in [b for b, lines in self.lines.items() if any(callee.search(x) for x in lines)]:
            while len(self.back[call]) == 1 and len(self.to[up := next(iter(self.back[call]))]) == 1:
                call = up
            if len(self.back[call]) != 1:
                yield None
                continue
            (fork,) = self.back[call]
            alt = self.to[fork] - {call}
            # Climb a short-circuit guard chain (raw trip-count check -> alias/no-wrap checks -> call) sharing the same fallback target(s).
            guard_chain = {fork}
            cur = fork
            while len(self.back[cur]) == 1:
                (up,) = self.back[cur]
                if self.to[up] - {cur} == alt:
                    guard_chain.add(up)
                    cur = up
                else:
                    break
            yield set().union(*(self.reach(self.to, b, guard_chain) for b in alt)) - self.reach(self.to, call, guard_chain)


def fast_name(guard):
    """The copy of the loop, as evis_clang_guard.cpp calls it"""
    function, _, number = guard.params["id"].rpartition("#")
    return f"{function}.pare.fast.{number}"


def useful(guards, result, ir):
    """{id of a guard: "kept: ..." or "dropped: ..."}. `result`: what the arbiter says with all of them. `ir`: the file that LLVM made of the code with all of them. One stays if
      * the arbiter has put a kernel into its copy of the loop, or
      * LLVM's vectorizer has made vector code of the copy, and none of the loop itself, which still stands beside the call.
    If that cannot be seen the guard goes. Then the loop is what the programmer wrote.

    A copy that has become memcpy or memset is not enough. It is only entered from 32 turns on, and the loops of this kind in evis_bench/train_cc.py write as many tabs as a
    JSON value is deep (cJSON) or copy the few tags of a pattern (tre). There the guard is all that runs: 1.4% more instructions in cJSON_Print, 5.8% in a search of tre with a
    back-reference. See docs/fix_cc_and_fmuladd_report.md."""
    text = Path(ir).read_text(encoding="utf-8", errors="replace")
    marks = set(re.findall(r'^!(\d+) = !\{!"llvm\.loop\.isvectorized", i32 1\}$', text, re.M))
    marked = {n for n, x in re.findall(r"^!(\d+) = distinct !\{(.*)\}$", text, re.M) if marks & set(re.findall(r"!(\d+)", x))}
    functions = {m[1].strip('"'): m[0] for m in re.finditer(rf"^define [^\n]*?@({NAME})\(.*?^\}}$", text, re.M | re.S)}
    kernels = {d.candidate.function: d.candidate.plan_kind for d in result.accepted if d.candidate.section == "stage2_lowering"}

    def say(g):
        name = fast_name(g)
        if name in kernels:
            return f"kept: {kernels[name]}"
        callee = re.compile(rf'@"?{re.escape(name)}"?\(')
        around = [Body(body, marked) for f, body in functions.items() if f != name and callee.search(body)]
        beside = [(body, blocks) for body in around for blocks in body.beside(callee)]
        if name not in functions or not beside:
            return "dropped: nothing calls the copy"
        copy = Body(functions[name], marked)
        no_wrap = bool((getattr(g, "evidence", None) or {}).get("no_wrap"))
        if any(blocks is None for _, blocks in beside):
            if not copy.vectorized(set(copy.lines)) and not no_wrap:
                calls = sorted(set(re.findall(r"@llvm\.(mem(?:cpy|move|set))\.", functions[name])))
                return "dropped: no kernel, and no vector loop in the copy" + (f", only {' and '.join(calls)}" if calls else "")
            return "dropped: the loop itself was not found"
        if copy.vectorized(set(copy.lines)):
            if not any(body.vectorized(blocks) for body, blocks in beside):
                if not no_wrap and copy.has_memcheck() and copy.pure_vector_copy():
                    return "dropped: copy keeps a runtime alias check for a pure memory copy"
                return "kept: LLVM makes vector code of the copy, and not of the loop itself"
            if no_wrap:
                copy_lines = [x for b in copy.lines for x in copy.lines[b]]
                min_beside_wraps = min(wrap32_ops(x for b in blocks for x in body.lines[b]) for body, blocks in beside)
                if wrap32_ops(copy_lines) < min_beside_wraps:
                    return "kept: proved 32-bit no-wrap guard eliminates index wrapping"
            return "dropped: LLVM makes vector code of the loop itself"
        if no_wrap:
            calls = sorted(set(re.findall(r"@llvm\.(mem(?:cpy|move|set))\.", functions[name])))
            if not (calls and not list(copy.loops(set(copy.lines)))):
                copy_lines = [x for b in copy.lines for x in copy.lines[b]]
                if wide(copy_lines) and not any(wide(x for b in blocks for x in body.lines[b]) for body, blocks in beside):
                    return "kept: proved 32-bit no-wrap guard enables vector code"
                min_beside_wraps = min(wrap32_ops(x for b in blocks for x in body.lines[b]) for body, blocks in beside)
                if wrap32_ops(copy_lines) < min_beside_wraps:
                    return "kept: proved 32-bit no-wrap guard eliminates index wrapping"
        calls = sorted(set(re.findall(r"@llvm\.(mem(?:cpy|move|set))\.", functions[name])))  # the work of another pass, and most such loops are short
        return "dropped: no kernel, and no vector loop in the copy" + (f", only {' and '.join(calls)}" if calls else "")
    return {g.params["id"]: say(g) for g in guards}


def proved_guards(seen, only):
    """Candidates for the drafts that both solvers accept. The other engines have to wait: these contracts are about code that nobody will compile."""
    from evis_opt import _context, vec
    only.mkdir()
    (only / "clang_guard").symlink_to(seen / "survey/clang_guard")
    with _context.environment(EVIS_SINGLE_FRONTEND=None):  # as in driver.candidates
        return driver.wanted(c for c in vec.candidates(seen / "contracts", only, int(os.environ.get("EVIS_WORKERS") or 1)) if c.section == "stage0_clang_guards")


def chosen():
    """The selected backend, or the reason for keeping clang's object."""
    want = os.environ.get("EVIS_BACKEND") or "auto"
    try:
        back = driver.backend(want)
        return back, None if back else "EVIS_BACKEND=off"
    except driver.Unavailable as e:
        if want != "auto":
            raise
        return None, str(e)


def main(argv, cxx=False):
    compiler = clang(cxx)
    if compiler is None:
        print("evis-cc: no clang. Run tools/pare_clang/fetch_clang.sh or set EVIS_CLANG", file=sys.stderr)
        return 127
    command = [compiler, *argv]
    one, why = job(argv, cxx)
    if one is None:
        if os.environ.get("EVIS_VERBOSE") == "1":
            driver.say(f"clang alone: {why}")
        return driver.execute(command)
    source, out, flags, level = one
    once = Once.fit(compiler, argv, cxx, source, out)
    if once is None and (r := subprocess.run(command)).returncode:
        return r.returncode

    def end(status):
        """Nothing was replaced. The object is there, or clang has begun it, or it is made now"""
        return (once.unchanged() if once else 0) or status
    try:
        back, why = chosen()
        if back is None:
            driver.say(f"{source}: clang alone. {why}") if os.environ.get("EVIS_VERBOSE") == "1" or driver.strict() else None
            return end(1 if driver.strict() and why != "EVIS_BACKEND=off" else 0)
        with contextlib.ExitStack() as stack:
            stack.enter_context(nameless())
            keep = os.environ.get("EVIS_KEEP")
            if keep:
                Path(keep).mkdir(parents=True, exist_ok=True)
            work = Path(tempfile.mkdtemp(prefix=f"evis-{source.stem}-", dir=keep)).resolve()
            if not keep:
                stack.callback(shutil.rmtree, work, ignore_errors=True)
            whole = once is not None and not once.front(work)
            if whole:
                once.whole()  # or Stop: then this is the end, and clang has said why
            got = with_libevis(source, flags, level, work, back, None if whole else once)
            if got is None or not any(x.get("action") in driver.DONE for x in got[2]):
                return end(0)
            obj, made, log = got
            if driver.binary_kind(obj) != "object":
                raise driver.Failed("llc wrote no object")
            if once:
                once.speak()
            near = out.with_name(f".{out.name}.evis-{os.getpid()}")
            shutil.copyfile(obj, near)
            os.replace(near, out)
            driver.write_lock(out, back, made, log)
            if os.environ.get("EVIS_VERBOSE") == "1":
                for x in log:
                    driver.say(f"{x.get('function') or x.get('loop')}: {x.get('kind', 'guard')} {x['action']} {x.get('why', '')}".rstrip())
    except Stop as e:
        return e.args[0]
    except (Exception, SystemExit) as e:  # noqa: BLE001  (the object of clang is there and stays, or is made now)
        driver.say(f"{source}: unchanged. {type(e).__name__}: {e}"[:900])
        return end(1 if driver.strict() else 0)
    finally:
        if once:
            once.close()
    return 0

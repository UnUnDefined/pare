#!/usr/bin/env python3
"""Engine C of libevis.so: proved hints, multiplications left alone, guards for C loops, the trace.

    python3 -B tools/test_evis_hints_plugin.py [-v] [class or test ...]
    python3 -B tools/test_evis_hints_plugin.py --build [plain | asan | old]      only compile, for running the parts one by one

The `opt` that belongs to rustc's own libLLVM (23.1) runs its real pipelines, `default<O3>` and `lto<O3>`, on what clang makes of `SOURCE`. The plans are
written here, by the real plan writer. The hints in them are true for all inputs, which is easy to see and which LLVM does not find out.
Every program is also run, and has to compute what the program without the plugin computes. The classes that end in `Sanitized` do all of it again with
AddressSanitizer and UndefinedBehaviorSanitizer in the plugin.

Which plugin: libevis.so, if llvm-plugin/evis/evis_plugin.cpp is there. Before the tracks are merged it is not. Then the two files of Engine C are linked with
`ENTRY` and with whatever stands in for the common files under target/e1-hints-test/core/, which is not in git. Without that either, only
`Compiles` runs. Work files go to a directory of each run under target/e1-hints-test/, so several runs may go side by side.
"""
import ctypes as ct
import functools
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from evis_opt import plan_schema  # noqa: E402

HOME = ROOT / "target/e1-hints-test"
PLUGIN = ROOT / "llvm-plugin"
MINE = [PLUGIN / "evis/evis_hints.cpp", PLUGIN / "evis/evis_clang_guard.cpp"]
WORKERS = max(1, int(os.environ.get("EVIS_WORKERS") or os.environ.get("PARE_WORKERS") or 1))
WHERE = {"default<O3>": "optimizer_early", "lto<O3>": "vectorizer_start"}  # pipeline -> where the hints go in
ZERO = "0" * 64

# What evis_plugin.cpp does with Engine C.
ENTRY = r"""
#include "evis_hints.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Plugins/PassPlugin.h"
using namespace llvm;
using namespace evis;
using namespace evis::hints;

extern "C" LLVM_ATTRIBUTE_VISIBILITY_DEFAULT PassPluginLibraryInfo llvmGetPassPluginInfo() {
  return {LLVM_PLUGIN_API_VERSION, "evis-hints-test", LLVM_VERSION_STRING, [](PassBuilder &PB) {
            const EvisConfig &C = EvisConfig::get();
            const AntiSlpConfig Slp = AntiSlpConfig::from(C);
            PB.registerPipelineParsingCallback([Slp](StringRef Name, FunctionPassManager &FPM, ArrayRef<PassBuilder::PipelineElement>) {
              if (Name != "evis-anti-slp")
                return false;
              FPM.addPass(EvisAntiSlpPass(Slp));
              return true;
            });
            if (!C.active())
              return;
            auto Simplify = [&PB](OptimizationLevel L) {
              InternalPipelineScope Own;
              return PB.buildFunctionSimplificationPipeline(L, ThinOrFullLTOPhase::None);
            };
            const bool Hints = C.surveys(Engine_Hints) || !PlanLoader::get().Stage1Hints.empty();
            auto Veto = registerAntiSlpVeto(PB, Slp);
            auto Early = std::make_shared<bool>(false);
            auto Link = makeHintsLinkState();
            PB.registerOptimizerEarlyEPCallback([=](ModulePassManager &MPM, OptimizationLevel L, ThinOrFullLTOPhase Phase) {
              if (L == OptimizationLevel::O0 || Phase == ThinOrFullLTOPhase::ThinLTOPreLink || InternalPipelineScope::active())
                return;
              *Early = true; // the vectorizer of this pipeline comes next
              if (EvisConfig::get().ClangGuard.Mode != EvisConfig::GuardMode::Off)
                MPM.addPass(EvisClangGuardPass(Simplify(L)));
              if (Hints)
                MPM.addPass(EvisHintsPass(L, Simplify(L), Phase != ThinOrFullLTOPhase::FullLTOPreLink));
            });
            PB.registerVectorizerStartEPCallback([=](FunctionPassManager &FPM, OptimizationLevel L) {
              if (L == OptimizationLevel::O0 || InternalPipelineScope::active())
                return;
              if (!std::exchange(*Early, false) && Hints)
                FPM.addPass(EvisHintsPass(L, Simplify(L), true, Link));
              if (Veto)
                FPM.addPass(EvisAntiSlpPass(Slp, Veto));
            });
            PB.registerFullLinkTimeOptimizationLastEPCallback([=](ModulePassManager &MPM, OptimizationLevel L) {
              if (L == OptimizationLevel::O0)
                return;
              if (Hints)
                MPM.addPass(EvisHintsLinkEndPass(Link));
              MPM.addPass(EvisTracePass());
            });
            PB.registerOptimizerLastEPCallback([](ModulePassManager &MPM, OptimizationLevel, ThinOrFullLTOPhase) { MPM.addPass(EvisTracePass()); });
          }};
}
"""

# The square of a number is 0, 1 or 4 modulo 8, and LLVM only knows that it is not 2, 3, 6 or 7.
SOURCE = r"""
typedef unsigned char u8; typedef unsigned u32; typedef unsigned long u64;
extern void abort(void) __attribute__((noreturn));
static inline u64 rol(u64 x, int k) { return x << k | x >> (64 - k); }
static inline u32 rol32(u32 x, int k) { return x << k | x >> (32 - k); }
#define EACH for (u64 i = 0; i < n; ++i)

u32 squares(const u32 *s, u64 n) { u32 t = 0; EACH { u32 x = s[i], r = x * x & 7; if (r == 5) abort(); t += x ^ r; } return t; }
u32 choice(const u32 *s, u64 n, u32 k) { u32 t = k; EACH { u32 x = s[i], r = x * x & 7; t = rol32(t, 3) ^ (r == 5 ? t / 7 : x); } return t; }
u8 classes(const u8 *s, u64 n) { u8 t = 0; EACH { u8 c = s[i], v; switch (c) { case 3: case 9: v = 1; break; case 7: v = 9; break; case 0: case 1: v = 77; break;
    default: if (c >= 10 && c <= 99) { if (c % 3 == 1) v = 4; else v = c ^ 3; } else if (c % 5 == 2) v = 200; else v = c * 7; } t = (u8)((u8)(t << 1 | t >> 7) * 5) ^ v; } return t; }
/* Whether these abort can be told before they start. LLVM would take the check out of the second one if it could count the turns up to it. */
u64 window(const u32 *s, u64 n, const u32 *w, u64 m, u64 d) { u64 t = 0; EACH { u64 at = (s[i] & 255) + d; if (at >= m) abort(); t = rol(t, 7) ^ w[at]; } return t; }
void stride(u32 *restrict o, const u32 *restrict s, u64 n, u64 m, u64 d) { EACH { if ((i & d) >= m) abort(); o[i] = s[i] * 3 ^ (s[i] >> 5); } }

#define M 0x9fb21c651e98df25ul
#define FOUR for (int j = 0; j < 4; ++j)
u64 lanes_diffuse(const u64 *p, u64 n, u64 k) { u64 a[4] = {k ^ 0x1234567, k ^ 0x89abcde, ~k, rol(k, 9)};
    EACH { u64 b[4]; FOUR { u64 x = (a[j] ^ p[4 * i + j]) * M; x ^= (x >> 32) >> (x >> 60); b[j] = x * M; } a[0] = b[1]; a[1] = b[2]; a[2] = b[3]; a[3] = b[0]; } return a[0] ^ a[1] ^ a[2] ^ a[3]; }
void lanes_rotate(u64 *restrict s, const u64 *restrict p, u64 n) { u64 a = s[0], b = s[1], c = s[2], d = s[3];
#define ROUND(v, j) v = rol(v + p[4 * i + j] * 0xd6e8feb86659fd93ul, 31) * 0xa0761d6478bd642ful
    EACH { ROUND(a, 0); ROUND(b, 1); ROUND(c, 2); ROUND(d, 3); } s[0] = a; s[1] = b; s[2] = c; s[3] = d; }
void lanes_short(u32 *restrict s, const u32 *restrict p, u64 n) { u32 a = s[0], b = s[1], c = s[2], d = s[3];
#define ROUND32(v, j) v = rol32(v + p[4 * i + j] * 0x85ebca77u, 13) * 0x9e3779b1u
    EACH { ROUND32(a, 0); ROUND32(b, 1); ROUND32(c, 2); ROUND32(d, 3); } s[0] = a; s[1] = b; s[2] = c; s[3] = d; }
/* SLP is right about these. */
void clean_floats(double *restrict s, const double *restrict p, u64 n) { double a = s[0], b = s[1], c = s[2], d = s[3];
    EACH { a = a * 0.5 + p[4 * i]; b = b * 0.5 + p[4 * i + 1]; c = c * 0.5 + p[4 * i + 2]; d = d * 0.5 + p[4 * i + 3]; } s[0] = a; s[1] = b; s[2] = c; s[3] = d; }
void clean_words(u32 *restrict s, const u32 *restrict p, u64 n) { u32 a = s[0], b = s[1], c = s[2], d = s[3];
#define STEP(v, j) v = (v ^ p[4 * i + j]) + 0x9e3779b9u, v ^= v >> 15
    EACH { STEP(a, 0); STEP(b, 1); STEP(c, 2); STEP(d, 3); } s[0] = a; s[1] = b; s[2] = c; s[3] = d; }
/* Mixing like that of lanes_diffuse, next to so much that is better off in vectors that SLP stays. */
#define FLAT __attribute__((flatten))
FLAT u64 beside_floats(const u64 *p, u64 n, u64 k, double *restrict s, const double *restrict q) { clean_floats(s, q, n); return lanes_diffuse(p, n, k); }
#define WORDS clean_words(s, q, n); clean_words(s, q + 4, n); clean_words(s, q + 8, n); clean_words(s, q + 12, n);
FLAT u64 beside_words(const u64 *p, u64 n, u64 k, u32 *restrict s, const u32 *restrict q) { WORDS WORDS WORDS WORDS return lanes_diffuse(p, n, k); }

/* A store through u8 * may change the length and the pointers that the loop reads. */
struct bytes { u8 *data; u64 len; };
void invert(struct bytes *b) { for (u64 i = 0; i < b->len; ++i) b->data[i] = ~b->data[i]; }
void blend(struct bytes *d, const struct bytes *s, u32 a) { for (u64 i = 0; i < d->len; ++i) d->data[i] = (d->data[i] * a + s->data[i] * (256 - a)) >> 8; }
void plain(u32 *d, const u32 *s, u64 n) { EACH d[i] = s[i] * 3 + 1; }
u32 only_reads(const struct bytes *b) { u32 t = 0; for (u64 i = 0; i < b->len; ++i) t = t * 31 + b->data[i]; return t; }
"""
HINTED = ("squares", "choice", "classes", "window", "stride")
LANES = ("lanes_diffuse", "lanes_rotate")
CLEAN = ("clean_floats", "clean_words")


def class_of(c):
    if c in (3, 9):
        return 1
    if c in (7, 0, 1):
        return 9 if c == 7 else 77
    if 10 <= c <= 99:
        return 4 if c % 3 == 1 else c ^ 3
    return 200 if c % 5 == 2 else c * 7 & 255


# -- building ------------------------------------------------------------------------------------------------------------------

def run(*cmd, env=None, **more):
    r = subprocess.run([str(c) for c in cmd], env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, **more)
    if r.returncode:
        raise AssertionError(f"{' '.join(map(str, cmd))[:600]}\nended with {r.returncode}\n{r.stderr[-4000:]}")
    return r


@functools.lru_cache(None)
def llvm():
    return Path(run("bash", PLUGIN / "fetch_headers.sh").stdout.strip())


@functools.lru_cache(None)
def clang():
    return Path(run("bash", ROOT / "tools/pare_clang/fetch_clang.sh").stdout.strip()) / "bin/clang"


def flags():
    """Those of build_evis.sh, read from there."""
    text = re.search(r"^FLAGS=\((.*?)\)$", (PLUGIN / "build_evis.sh").read_text(), re.M | re.S)[1]
    return text.split()


SANITIZE = ["-O1", "-g", "-fno-omit-frame-pointer", "-fsanitize=address,undefined", "-fno-sanitize=vptr", "-fno-sanitize-recover=undefined"]


def write_once(path, make):
    """The file `path`, made by `make(temporary path)` if it is not there. Its name says what it was made of, so it never gets old."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        make(tmp)
        os.replace(tmp, path)
    return path


def compiled(source, kind):
    more = SANITIZE if kind == "asan" else []
    seen = hashlib.sha256("\0".join([*flags(), *more, source.read_text(), *(p.read_text() for p in sorted((PLUGIN / "evis").glob("*.h")))]).encode()).hexdigest()[:16]
    return write_once(HOME / "obj" / f"{source.stem}-{kind}-{seen}.o",
                      lambda out: run("g++", *flags(), *more, f"-I{PLUGIN / 'evis'}", "-isystem", llvm() / "include", "-x", "c++", "-c", source, "-o", out))


@functools.lru_cache(None)
def plugin(kind="plain"):
    """The library to load. "old": libpare_hints.so and libpare_clang_guard.so, which this is a port of."""
    if kind == "old":
        if not (PLUGIN / "pare_hints.cpp").exists():
            raise unittest.SkipTest("the old plugins are gone")
        return tuple(Path(run("bash", PLUGIN / s, HOME / "old").stdout.strip()).resolve() for s in ("build_hints.sh", "build_clang.sh"))
    if (PLUGIN / "evis/evis_plugin.cpp").exists():
        return Path(run("bash", PLUGIN / "build_evis.sh", env={**os.environ, **({"SANITIZE": "1"} if kind == "asan" else {})}).stdout.strip())
    core = sorted((HOME / "core").glob("*.cpp"))
    if not core:
        raise unittest.SkipTest("neither evis_plugin.cpp nor anything that stands in for the common files")
    entry = write_once(HOME / f"entry-{hashlib.sha256(ENTRY.encode()).hexdigest()[:16]}.cpp", lambda out: out.write_text(ENTRY))
    with ThreadPoolExecutor(WORKERS) as pool:
        objects = list(pool.map(lambda s: compiled(s, kind), [*MINE, *core, entry]))
    key = hashlib.sha256("".join(o.name for o in objects).encode()).hexdigest()[:16]
    sysroot = run("rustc", "--print", "sysroot").stdout.strip()
    return write_once(HOME / f"libevis-hints-{kind}-{key}.so", lambda out: run(
        "g++", *(SANITIZE if kind == "asan" else []), "-shared", *objects, "-o", out, f"-L{sysroot}/lib", "-l:libLLVM.so.23.1-rust-1.99.0-nightly",
        *([] if kind == "asan" else ["-Wl,--no-undefined"]), "-Wl,-z,now", "-Wl,-Bsymbolic-functions"))


# -- running opt ---------------------------------------------------------------------------------------------------------------

_run = tempfile.TemporaryDirectory(prefix="run-", dir=(HOME.mkdir(parents=True, exist_ok=True), HOME)[1])
WORK = Path(_run.name)


@functools.lru_cache(None)
def source(name="t", change=None, *more):
    """SOURCE as clang hands it to its first pass, as text. `change`: a pair of texts, to be exchanged."""
    c, ll = WORK / f"{name}.c", WORK / f"{name}.ll"
    c.write_text(SOURCE.replace(*change) if change else SOURCE)
    run(clang(), "-O3", "-march=x86-64-v3", "-w", "-Xclang", "-disable-llvm-passes", "-emit-llvm", "-S", *more, c, "-o", ll)
    return ll


@functools.lru_cache(None)
def before(pipeline, name="t", change=None):
    """What goes into that pipeline. Into the one of a link goes what the compiler has simplified. It leaves the loops as they are here, so that the hints find
    the same blocks in both, and so that it is the link that makes vectors."""
    ll = source(name, change)
    if pipeline == "default<O3>":
        return ll
    out = ll.with_suffix(".pre.ll")
    run(llvm() / "bin/opt", "-passes=lto-pre-link<O3>", "-disable-loop-unrolling", "-vectorize-loops=false", "-vectorize-slp=false", "-S", ll, "-o", out)
    return out


def opt(kind, ll, pipeline, name, **env):
    """The finished IR of `ll`, as a file. Plugins only do what `env` asks for. `kind` None: without any."""
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("EVIS_", "PARE_"))}
    clean |= {"LD_LIBRARY_PATH": str(llvm() / "lib"), **{k: str(v) for k, v in env.items()}}
    plugins = () if kind is None else plugin("old") if kind == "old" else (plugin(kind),)
    if kind == "asan":
        clean |= {"LD_PRELOAD": run("g++", "-print-file-name=libasan.so").stdout.strip(), "UBSAN_OPTIONS": "print_stacktrace=1",
                  "ASAN_OPTIONS": "detect_leaks=1:alloc_dealloc_mismatch=0:detect_container_overflow=0:check_initialization_order=1:detect_stack_use_after_return=1"}
    out = WORK / f"{name}.ll"
    r = subprocess.run([llvm() / "bin/opt", *(f"-load-pass-plugin={p}" for p in plugins), f"-passes={pipeline}", "-S", ll, "-o", out], env=clean, capture_output=True, text=True)
    errors = [x for x in r.stderr.splitlines() if "runtime error:" in x or "ERROR: AddressSanitizer" in x]
    leaks = [b for b in r.stderr.split("\n\n") if "leak of" in b and re.search(r"evis_(hints|clang_guard)\.cpp", b)]  # LLVM itself is not looked at
    if errors or leaks or (r.returncode and "LeakSanitizer" not in r.stderr):
        raise AssertionError(f"opt {name} {env}: {r.returncode}\n{r.stderr[-5000:]}")
    return out


def functions(ll):
    """{name: text of the function}"""
    return {m[1]: m[0] for m in re.finditer(r"^define [^@]*@([\w.]+)\(.*?^}", ll.read_text(), re.M | re.S)}


def body(text):
    """A function without its first line and without the numbers that LLVM hands out in the order in which it prints."""
    return re.sub(r"([!#])\d+", r"\1", text.split("{\n", 1)[1])


def differ(old, new):
    """The functions of `old` that are not the same in `new`."""
    return {f for f in old if f not in new or body(old[f]) != body(new[f])}


def lines(path, **want):
    if not path.exists():
        return []
    return [r for r in map(json.loads, path.read_text().splitlines()) if all(r.get(k) == v for k, v in want.items())]


def plan(name, **sections):
    path = WORK / f"{name}.json"
    plan_schema.write_plan(path, plan_schema.build_plan(sections, ZERO, ZERO))
    return path


@functools.lru_cache(None)
def library(ll):
    """The program, to be called."""
    o = ll.with_suffix(".o")
    run(llvm() / "bin/llc", "-O2", "-relocation-model=pic", "-filetype=obj", ll, "-o", o, env={**os.environ, "LD_LIBRARY_PATH": str(llvm() / "lib")})
    run("g++", "-shared", o, "-o", ll.with_suffix(".so"))
    return ct.CDLL(str(ll.with_suffix(".so")))


# -- calling it ----------------------------------------------------------------------------------------------------------------

def array(kind, values):
    return (kind * max(1, len(values)))(*values)


def call(lib, name, *args, result=ct.c_uint64):
    f = getattr(lib, name)
    f.restype = result
    return f(*args)


def hinted_results(lib):
    """What the hinted functions give, on both sides of every test in front of a loop, and never so that one of them aborts."""
    rng, out = random.Random(11), []
    U = ct.c_uint64
    for n in (0, 1, 2, 7, 8, 9, 31, 64, 100, 257):
        words = [rng.choice((rng.getrandbits(32), rng.getrandbits(3))) for _ in range(n)]
        s, w = array(ct.c_uint32, words), array(ct.c_uint32, [rng.getrandbits(32) for _ in range(700)])
        out.append(call(lib, "squares", s, U(n), result=ct.c_uint32))
        out += [call(lib, "choice", s, U(n), ct.c_uint32(k), result=ct.c_uint32) for k in (0, 5, 2**32 - 1)]
        top = max((x & 255 for x in words), default=0)
        for m, d in ((700, 0), (700, 444), (700, min(445, 699 - top)), (700, 699 - top), (256, 0), (top + 1, 0), (0 if not n else top + 9, 0 if not n else 8)):
            out.append(call(lib, "window", s, U(n), w, U(m), U(d)))
        for m, d in ((700, 0), (700, 700 - n), (n, 0), (n + 3, 3), (n + 1, 1), (n, 2**64 - 1)):
            o = array(ct.c_uint32, [7] * 1000)
            call(lib, "stride", o, s, U(n), U(m), U(d), result=None)
            out.append(bytes(o))
    all_ = array(ct.c_uint8, list(range(256)) + [rng.randrange(256) for _ in range(800)])
    out += [call(lib, "classes", ct.byref(all_, at), U(n), result=ct.c_uint8) for at, n in [(c, 1) for c in range(256)] + [(0, 256), (256, 800), (9, 0)]]
    return out


def lane_results(lib):
    rng, out = random.Random(5), []
    for n in (0, 1, 2, 3, 8, 33):
        p = array(ct.c_uint64, [rng.choice((0, 2**64 - 1, rng.getrandbits(64))) for _ in range(4 * n)])
        f = array(ct.c_double, [rng.uniform(-1e3, 1e3) for _ in range(4 * n)])
        out.append(call(lib, "lanes_diffuse", p, ct.c_uint64(n), ct.c_uint64(rng.getrandbits(64))))
        for name, kind, data in (("lanes_rotate", ct.c_uint64, p), ("lanes_short", ct.c_uint32, p), ("clean_words", ct.c_uint32, p), ("clean_floats", ct.c_double, f)):
            state = array(kind, [rng.randrange(2**31) for _ in range(4)])
            call(lib, name, state, data, ct.c_uint64(n), result=None)
            out.append(bytes(state))
    return out


def guard_results(lib):
    """Two buffers in one piece of memory, apart, overlapping, and on top of the very structs that hold their lengths and addresses."""
    rng, out = random.Random(3), []
    for n in (0, 1, 31, 32, 33, 64, 100, 511):
        for gap in (n, n + 1, 600, 1, 0, 7, 16, 33):
            for down in (False, True):
                memory = (ct.c_uint8 * 3200)(*(rng.randrange(256) for _ in range(3200)))  # the buffers end below 1800
                base = ct.addressof(memory)
                heads = (ct.c_uint64 * 4).from_buffer(memory, 3000)
                x, y = (600 + gap, 600) if down else (600, 600 + gap)
                heads[:] = [base + x, n, base + y, n]
                a, b = ct.c_void_p(base + 3000), ct.c_void_p(base + 3016)
                call(lib, "blend", a, b, ct.c_uint32(rng.randrange(257)), result=None)
                call(lib, "invert", b, result=None)
                call(lib, "plain", ct.c_void_p(base + x), ct.c_void_p(base + y), ct.c_uint64(n // 4), result=None)
                got = bytearray(memory)
                got[3000:3032] = bytes(v for h, o in zip(heads, (base, 0, base, 0)) for v in ((h - o) % 2**64).to_bytes(8, "little"))
                out += [bytes(got), call(lib, "only_reads", a, result=ct.c_uint32)]
    # The buffer begins at the length itself. The first turn makes 1 out of 254 and 0 out of 255, so the loop ends there. With the old length it would go on.
    for size in (254, 255):
        memory = (ct.c_uint8 * 2048)(*(rng.randrange(256) for _ in range(2048)))
        base = ct.addressof(memory)
        (ct.c_uint64 * 2).from_buffer(memory, 1000)[:] = [base + 1008, size]
        call(lib, "invert", ct.c_void_p(base + 1000), result=None)
        out.append(bytes(memory[:1000]) + bytes(memory[1008:]))
    return out


# -- hints that are true -------------------------------------------------------------------------------------------------------

def survey(kind, pipeline, name="t", change=None, tag=""):
    """{function: record} of what goes into the pipeline, and what came out."""
    where = WORK / f"survey-{kind}-{pipeline[:3]}-{name}{tag}"
    out = opt(kind, before(pipeline, name, change), pipeline, f"{where.name}-out", EVIS_SURVEY=where)
    return {r["function"]: r for f in (where / "hints").glob("record-*.jsonl") for r in lines(f)}, out


def ways_out(r):
    """(block, where it goes, what it tests) of the way into the call of abort."""
    return [{"block": b, "to": to, "tests": x["tests"]} for b, x in enumerate(r["blocks"]) for to in sorted(set(x["to"])) if "tests" in x and r["blocks"][to]["ops"][-1] == "unreachable"]


def loop_of(r, block):
    return next({"header": x["header"], "depth": x["depth"]} for x in r["loops"] if x["header"] == r["blocks"][block]["loop"])


def op(name, width, **more):
    return {"op": name, "w": width, **more}


def true_hints(records):
    """One entry for each of HINTED, for a plan."""
    hints = {}
    (way,), r = ways_out(records["squares"]), records["squares"]
    hints["squares"] = {"id": "squares#edge", "kind": "edge", **way, "loop": loop_of(r, way["block"]), "requires": []}
    r = records["choice"]
    ((b, at, says),) = [(b, at, says) for b, x in enumerate(r["blocks"]) for at, says in x["bits"] if re.fullmatch(r"icmp (eq|ne) i32", says) and x["loop"] >= 0]
    hints["choice"] = {"id": "choice#bit", "kind": "bit", "block": b, "at": at, "value": " ne " in says, "tests": says, "loop": loop_of(r, b), "requires": []}
    r = records["classes"]  # v is merged in the one block of the loop that is not its header and begins with a phi
    (b,) = [b for b, x in enumerate(r["blocks"]) if x["ops"][0] == "phi" and x["loop"] >= 0 and x["loop"] != b]
    lb = r["loops"][0]["header"]
    la = r["blocks"][lb]["ops"].index("load")
    hints["classes"] = {"id": "classes#table", "kind": "table", "block": b, "at": 0, "tests": "phi i8", "w": 8, "of": op("value", 8, block=lb, at=la),
                        "values": [str(class_of(c)) for c in range(256)], "loop": loop_of(r, b), "requires": []}
    guards = {  # window(s, n, w, m, d): n >= 8, and then 256 <= m and d <= m - 256. stride(o, s, n, m, d): d <= m and n <= m - d, so d < m if there is a turn at all
        "window": ([op("arg", 64, at=1), op("const", 64, v="8"), op("ule", 1, a=[1, 0]), op("arg", 64, at=3), op("const", 64, v="256"), op("ule", 1, a=[4, 3]),
                    op("arg", 64, at=4), op("sub", 64, a=[3, 4]), op("ule", 1, a=[6, 7]), op("and", 1, a=[5, 8]), op("and", 1, a=[2, 9])], {"first": 2}),
        "stride": ([op("arg", 64, at=2), op("arg", 64, at=3), op("arg", 64, at=4), op("ule", 1, a=[2, 1]), op("sub", 64, a=[1, 2]), op("ule", 1, a=[0, 4]), op("and", 1, a=[3, 5])], {})}
    for f, (guard, more) in guards.items():
        r, (way,) = records[f], ways_out(records[f])
        home = loop_of(r, way["block"])
        size = len(next(x["blocks"] for x in r["loops"] if x["header"] == home["header"]))
        hints[f] = {"id": f"{f}#version", "kind": "version", "block": home["header"], "tests": f"loop of {size}", "ways": [way], "guard": guard, **more, "loop": home, "requires": ["guard"]}
    return [{"id": f"hint_{f}", "module": records[f]["module"], "function": f, "hook": records[f]["hook"], "ir_sha256": records[f]["fingerprint"], "blocks": len(records[f]["blocks"]),
             "hints": [h], "proof": "bitwuzla+z3:by hand"} for f, h in hints.items()]


# -- the tests -----------------------------------------------------------------------------------------------------------------

class Compiles(unittest.TestCase):
    def test_without_a_warning(self):
        r = run("bash", PLUGIN / "build_evis.sh", "--compile-only", *MINE)
        self.assertNotIn("warning", r.stderr)
        self.assertEqual(len(re.findall(r"^ok ", r.stderr, re.M)), 2, r.stderr)


def everywhere(test):
    """`test` once for each pipeline."""
    @functools.wraps(test)
    def each(self):
        for pipeline in WHERE:
            with self.subTest(pipeline=pipeline):
                test(self, pipeline)
    return each


class Case(unittest.TestCase):
    KIND = "plain"

    def opt(self, ll, pipeline, name, **env):
        return opt(self.KIND, ll, pipeline, f"{type(self).__name__}-{pipeline[:3]}-{name}", **env)

    @functools.lru_cache(None)
    def native(self, pipeline):
        return opt(None, before(pipeline), pipeline, f"{type(self).__name__}-{self.id().split('.')[-1]}-{pipeline[:3]}-native")

    def log(self, pipeline, name):
        return WORK / f"{type(self).__name__}-{pipeline[:3]}-{name}.jsonl"


class Hints(Case):
    def entries(self, pipeline):
        return true_hints(survey(self.KIND, pipeline)[0])

    def applied(self, pipeline, name, entries, **env):
        """(finished IR, what the log says: {hint: what became of it}, all of the log)"""
        log = self.log(pipeline, name)
        out = self.opt(before(pipeline), pipeline, name, EVIS_PLAN=plan(f"{type(self).__name__}-{pipeline[:3]}-{name}", stage1_hints=entries), EVIS_LOG=log, **env)
        said = lines(log, engine="hints")
        return out, {k: v for r in said for k, v in r["hints"]}, said

    @everywhere
    def test_recording_changes_nothing(self, p):
        records, out = survey(self.KIND, p)
        self.assertEqual(out.read_text(), self.native(p).read_text())
        self.assertLessEqual(set(functions(self.native(p))), set(records))
        self.assertEqual({r["hook"] for r in records.values()}, {WHERE[p]})

    @everywhere
    def test_all_kinds_are_applied(self, p):
        entries, native = self.entries(p), functions(self.native(p))
        out, did, said = self.applied(p, "all", entries)
        self.assertEqual(did, {h["id"]: "applied" for e in entries for h in e["hints"]})
        self.assertEqual(sum(r["rejected_functions"] for r in said), 0)
        new, text = functions(out), out.read_text()
        self.assertIn("@abort", native["squares"])
        self.assertNotIn("@abort", new["squares"])
        self.assertIn("udiv", native["choice"])
        self.assertNotIn("udiv", new["choice"])
        self.assertRegex(text, r"@evis_table\S* = private unnamed_addr constant \[256 x i8\]")
        self.assertIn("@evis_table", new["classes"])
        for f in ("window", "stride"):
            self.assertIn("@abort", new[f])  # the old loop is still there
        self.assertRegex(new["stride"], r"<8 x i32>")
        self.assertNotRegex(native["stride"], r"<8 x i32>")
        self.assertEqual(differ(native, new), set(HINTED))
        self.assertEqual(hinted_results(library(out)), hinted_results(library(self.native(p))))

    @everywhere
    def test_flags(self, p):
        entries, want = self.entries(p), hinted_results(library(self.native(p)))
        for flag in ("assume", "nocleanup", "noversions", "vector=force", "vector=early", "placebo"):
            out, did, said = self.applied(p, flag.replace("=", "-"), entries, EVIS_HINTS_FLAGS=flag)
            self.assertEqual(hinted_results(library(out)), want, flag)
            kinds = {h["id"]: h["kind"] for e in entries for h in e["hints"]}
            self.assertEqual(did, {} if flag == "placebo" else {i: "not asked for" if flag == "noversions" and k == "version" else "applied" for i, k in kinds.items()}, flag)
            if flag == "assume":
                self.assertGreater(sum("llvm.assume" in t for t in functions(out).values()), 0)

    @everywhere
    def test_a_broken_copy_is_noticed_and_nothing_is_touched(self, p):
        entries = self.entries(p)
        out, did, said = self.applied(p, "fault", entries, EVIS_FAULT_INJECT=1)
        self.assertEqual(set(did.values()), {"refused by the verifier"})
        self.assertEqual(sum(r["rejected_functions"] for r in said), len(HINTED))
        self.assertEqual(out.read_text(), self.native(p).read_text())  # no table is left behind either

    @everywhere
    def test_what_does_not_fit_is_left_alone(self, p):
        entries = self.entries(p)
        by = {e["function"]: e for e in entries}

        def changed(which, hint=None, **entry):
            e = json.loads(json.dumps(by[which]))
            e["hints"][0].update(hint or {})
            return {**e, **entry}
        way = by["stride"]["hints"][0]["ways"][0]
        other = "vectorizer_start" if WHERE[p] == "optimizer_early" else "optimizer_early"
        cases = {
            "the function is not the one of the proof": [changed("squares", ir_sha256="ab" * 32), changed("choice", blocks=by["choice"]["blocks"] + 1)],
            "proved at another place of the pipeline": [changed("squares", hook=other)],
            "no such function": [changed("squares", function="gone")],
            "malformed": [changed("squares", {"block": 10**6}), changed("choice", {"block": -1}), changed("classes", {"of": op("value", 8, block=999, at=0)}),
                          changed("window", {"loop": {"header": 77, "depth": 1}}), changed("stride", {"ways": [way, way]})],
            "not the loop of the proof": [changed("squares", {"loop": {**by["squares"]["hints"][0]["loop"], "depth": 2}})],
            "the condition is another one": [changed("choice", {"tests": "icmp ult i32"})],
            "no such condition": [changed("choice", {"at": 10**6})],
            "the branch tests something else": [changed("squares", {"tests": "icmp ult i8"})],
            "no such value": [changed("classes", {"at": 10**6})],
            "no such value in front of the loop": [changed("stride", {"guard": [op("arg", 1, at=99)]})],
        }
        native = self.native(p).read_text()
        for why, wrong in cases.items():
            out, did, _ = self.applied(p, re.sub(r"\W", "", why), wrong)
            if why == "malformed":
                self.assertIn(set(did.values()), (set(), {why}))
            else:
                self.assertEqual(set(did.values()), {why})
            self.assertEqual(out.read_text(), native, why)

    @everywhere
    def test_the_same_way_twice(self, p):
        e = self.entries(p)[0]
        e["hints"].append({**e["hints"][0], "id": "again"})
        _, did, _ = self.applied(p, "twice", [e])
        self.assertIn(did, ({}, {"squares#edge": "applied", "again": "malformed"}))

    @everywhere
    def test_a_changed_program_is_refused(self, p):
        """The plan is about a program that differs in one constant."""
        entries, change = self.entries(p), ("s[i] >> 5", "s[i] >> 6")
        path = before(p, "other", change)
        moved = [{**e, "module": str(path)} for e in entries]
        log = self.log(p, "other")
        self.opt(path, p, "other", EVIS_PLAN=plan(f"{type(self).__name__}-{p[:3]}-other", stage1_hints=moved), EVIS_LOG=log)
        did = {k: v for r in lines(log, engine="hints") for k, v in r["hints"]}
        self.assertEqual({k for k, v in did.items() if v != "applied"}, {"stride#version"})

    def test_nothing_is_rewritten_in_front_of_a_link(self):
        entries = [{**e, "id": f"{e['id']}_{h}", "hook": h} for e in self.entries("default<O3>") for h in WHERE.values()]
        ll = source()
        out = self.opt(ll, "lto-pre-link<O3>", "prelink", EVIS_PLAN=plan(f"{type(self).__name__}-prelink", stage1_hints=entries))
        self.assertEqual(out.read_text(), opt(None, ll, "lto-pre-link<O3>", f"{type(self).__name__}-prelink-native").read_text())

    @everywhere
    def test_old_names(self, p):
        """PARE_HINTS_* and a manifest of the old planner."""
        where, log = WORK / f"{type(self).__name__}-{p[:3]}-old-record", self.log(p, "old")
        where.mkdir()
        self.opt(before(p), p, "old-record", PARE_HINTS_RECORD=where)
        entries = true_hints({r["function"]: r for f in where.glob("record-*.jsonl") for r in lines(f)})
        path = old_manifest(where / "hints.json", entries)
        out = self.opt(before(p), p, "old", PARE_HINTS_FILE=path, PARE_HINTS_STATS=log, PARE_HINTS_ANTISLP=0)
        self.assertEqual({k: v for r in lines(log) for k, v in r["hints"]}, {h["id"]: "applied" for e in entries for h in e["hints"]})
        self.assertEqual(hinted_results(library(out)), hinted_results(library(self.native(p))))


def old_manifest(path, entries):
    fs = [{"module": e["module"], "function": e["function"], "fingerprint": e["ir_sha256"], "blocks": e["blocks"], "hints": e["hints"]} for e in entries]
    text = json.dumps({"schema": "pare.opt_hints.v1", "sha256": ZERO, "functions": fs}, indent=1) + "\n"
    path.write_text(text.replace(ZERO, hashlib.sha256(text.encode()).hexdigest(), 1))
    return path


class Trace(Case):
    @everywhere
    def test_what_became_of_the_loops(self, p):
        entries, trace = true_hints(survey(self.KIND, p, tag="-trace")[0]), self.log(p, "trace")
        path = plan(f"{type(self).__name__}-{p[:3]}", stage1_hints=entries)
        out = self.opt(before(p), p, "trace", EVIS_PLAN=path, EVIS_HINTS_FLAGS=f"trace={trace}")
        said = lines(trace)
        self.assertEqual({(r["function"], r["id"]) for r in said}, {("window", "window#version"), ("stride", "stride#version")})  # those that got a loop of their own
        wide = {f: [r["vector_instructions"] for r in said if r["function"] == f and r["vectorized"]] for f in ("window", "stride")}
        self.assertGreater(max(wide["stride"]), 0)  # the loop for the last turns is in there too, and has none
        self.assertEqual(wide["window"], [])
        self.assertEqual(hinted_results(library(out)), hinted_results(library(self.native(p))))

    @everywhere
    def test_no_name_without_a_trace(self, p):
        path = plan(f"{type(self).__name__}-{p[:3]}-none", stage1_hints=true_hints(survey(self.KIND, p, tag="-none")[0]))
        self.assertNotIn("evis.hint", self.opt(before(p), p, "none", EVIS_PLAN=path).read_text())


WIDE = {64: re.compile(r"= mul (?:\w+ )*<\d+ x i64>"), 32: re.compile(r"= mul (?:\w+ )*<\d+ x i32>")}


class AntiSlp(Case):
    def out(self, pipeline, name, ll=None, **env):
        log = self.log(pipeline, name)
        out = self.opt(ll or before(pipeline), pipeline, name, EVIS_LOG=log, **env)
        return out, functions(out), {r["function"]: r for r in lines(log, engine="anti_slp")}

    @everywhere
    def test_llvm_packs_them_by_itself(self, p):
        native = functions(self.native(p))
        self.assertTrue(any(WIDE[64].search(native[f]) for f in LANES), "then there is nothing to do here")
        self.assertRegex(native["lanes_short"], WIDE[32])

    @everywhere
    def test_64_bits(self, p):
        """And 32 bits: "auto" looks at both."""
        native = functions(self.native(p))
        packed = {f: 64 for f in LANES if WIDE[64].search(native[f])} | {"lanes_short": 32}
        out, new, said = self.out(p, "auto", EVIS_ANTI_SLP="auto")
        self.assertEqual({f for f, r in said.items() if r["what"] == "without SLP"}, set(packed))
        for f, bits in packed.items():
            self.assertRegex(native[f], WIDE[bits])
            self.assertNotRegex(new[f], WIDE[bits])
            self.assertGreater(said[f][f"packed_{bits}"], 0)
            self.assertRegex(said[f]["ir_sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(differ(native, new), set(packed))  # not one other function
        for f in CLEAN:
            self.assertRegex(new[f], r"= f?\w+ (?:\w+ )*<4 x (double|i32)>", f)
            self.assertNotIn(f, said)
        self.assertEqual(lane_results(library(out)), lane_results(library(self.native(p))))

    @everywhere
    def test_what_slp_does_well_is_worth_more(self, p):
        """SLP can only be left out for a whole function, so it stays if it packs floating point there, or much else."""
        native = functions(self.native(p))
        _, new, said = self.out(p, "beside", EVIS_ANTI_SLP="auto")
        for f, why in (("beside_floats", "SLP packs floating point too"), ("beside_words", "SLP packs much else")):
            self.assertRegex(native[f], WIDE[64])
            self.assertEqual(said[f]["what"], why)
            self.assertEqual(body(new[f]), body(native[f]))

    def test_in_the_compiler_and_in_the_link(self):
        """The compiler has an SLP pass too when a link is to follow. The plugin is there both times."""
        env = {"EVIS_ANTI_SLP": "auto"}
        pre, _, first = self.out("lto-pre-link<O3>", "stage1", source(), **env)
        out, new, _ = self.out("lto<O3>", "stage2", pre, **env)
        native = opt(None, opt(None, source(), "lto-pre-link<O3>", f"{type(self).__name__}-stage1-native"), "lto<O3>", f"{type(self).__name__}-stage2-native")
        for f in LANES:
            self.assertRegex(functions(native)[f], WIDE[64])
            self.assertEqual(first[f]["what"], "without SLP")
            self.assertNotRegex(new[f], WIDE[64])
        self.assertEqual(lane_results(library(out)), lane_results(library(native)))

    @everywhere
    def test_32_bits_only_if_asked(self, p):
        for name, env, scalar in (("off", {"EVIS_ANTI_SLP": "off"}, False), ("64", {"EVIS_ANTI_SLP": "64"}, False), ("both", {"EVIS_ANTI_SLP": "32,64"}, True), ("32", {"EVIS_ANTI_SLP": "32"}, True),
                                  ("words", {"PARE_HINTS_ANTISLP": 1, "PARE_HINTS_ANTISLP_WORDS": 1}, True)):
            out, new, _ = self.out(p, f"w{name}", **env)
            self.assertEqual(not WIDE[32].search(new["lanes_short"]), scalar, name)
            if name in ("off", "32"):
                self.assertEqual(differ(functions(self.native(p)), new) & set(LANES), set(), name)
            self.assertEqual(lane_results(library(out)), lane_results(library(self.native(p))), name)

    @everywhere
    def test_the_plan_decides(self, p):
        """Without a trial, for a function that the plan names, and only for the version of it that the plan means."""
        entry = {"id": "slp_1", "function": "lanes_short", "hook": "optimizer_early", "ir_sha256": "", "header": -1, "widths": [32], "mode": "suppress_32", "proof": "semantics_preserving"}
        prints = {}
        for name, sha, scalar in (("any", "", True), ("wrong", "cd" * 32, False), ("right", None, True)):
            sha = prints["lanes_short"] if sha is None else sha
            path = plan(f"{type(self).__name__}-{p[:3]}-{name}", stage3_anti_slp=[{**entry, "ir_sha256": sha}])
            _, new, said = self.out(p, f"plan-{name}", EVIS_PLAN=path)
            self.assertEqual(not WIDE[32].search(new["lanes_short"]), scalar, name)
            self.assertEqual(differ(functions(self.native(p)), new), {"lanes_short"} if scalar else set())
            self.assertEqual((set(said), said["lanes_short"]["what"], said["lanes_short"]["entry"]),
                             ({"lanes_short"}, "without SLP" if scalar else "the function is not the one of the plan", "slp_1"))
            if name == "wrong":
                prints["lanes_short"] = said["lanes_short"]["ir_sha256"]

    @everywhere
    def test_kernels_are_left_alone(self, p):
        """A function that was moved out, and one with a loop that a kernel was put into: SLP has its way, whatever the plan or the trial says."""
        text = before(p).read_text()
        for f in ("lanes_diffuse", "lanes_rotate", "lanes_short"):
            for how in ("outlined", "lowered"):
                if how == "outlined":
                    changed = re.sub(rf"^(define [^\n]*@{f}\([^\n]*?)( #\d+)", r'\1\2 "evis-outlined"', text, count=1, flags=re.M)
                else:
                    loops = "|".join(re.findall(r"!llvm\.loop !(\d+)", functions(before(p))[f]))  # the inner ones are gone when SLP comes
                    changed = re.sub(rf"^!({loops}) = distinct !{{!\1", r'\g<0>, !{!"evis.lowered"}', text, flags=re.M)
                self.assertNotEqual(changed, text)
                ll = WORK / f"{type(self).__name__}-{p[:3]}-{how}-{f}-in.ll"
                ll.write_text(changed)
                native = functions(opt(None, ll, p, f"{ll.stem}-native"))
                path = plan(f"{ll.stem}-plan", stage3_anti_slp=[{"id": "s", "function": f, "hook": "optimizer_early", "ir_sha256": "", "header": -1, "widths": [64], "mode": "suppress_64", "proof": "semantics_preserving"}])
                for name, env in (("auto", {"EVIS_ANTI_SLP": "32,64"}), ("plan", {"EVIS_PLAN": path})):
                    _, new, said = self.out(p, f"{how}-{f}-{name}", ll, **env)
                    self.assertEqual(body(new[f]), body(native[f]), (how, f, name))
                    self.assertEqual(said[f]["what"], "a kernel is in it", (how, f, name))

    @everywhere
    def test_a_processor_that_can(self, p):
        """AVX-512DQ multiplies 64 bits in vectors. LLVM's own table is asked, so the name is enough. For 32 bits it changes nothing: `vpmulld` is as slow."""
        ll = WORK / f"{type(self).__name__}-{p[:3]}-v4.ll"
        ll.write_text(re.sub(r'"target-cpu"="x86-64-v3" "target-features"="[^"]*"', '"target-cpu"="x86-64-v4"', before(p).read_text()))
        self.assertIn('"x86-64-v4"', ll.read_text())
        out, _, said = self.out(p, "v4-out", ll, EVIS_ANTI_SLP="64")
        self.assertEqual((out.read_text(), said), (opt(None, ll, p, f"{ll.stem}-native").read_text(), {}))

    def test_alone_it_only_writes_to_the_log(self):
        ll = before("lto<O3>")
        try:
            _, _, said = self.out("function(evis-anti-slp)", "alone", ll, EVIS_ANTI_SLP="auto")
        except AssertionError as e:
            if "unknown" in str(e):
                self.skipTest("this library gives the pass no name")
            raise
        self.assertIn("without SLP", {r["what"] for r in said.values()})
        self.assertEqual(functions(WORK / f"{type(self).__name__}-fun-alone.ll"), functions(opt(None, ll, "verify", f"{type(self).__name__}-alone-native")))


class ClangGuard(Case):
    """Drafts, and drafts that were finished. That a guard implies what it has to is for apart_guard.py to prove, and tested in test_pare_clang.py."""
    P = "default<O3>"

    def draft(self, name, old=False, **env):
        where, log = WORK / f"{type(self).__name__}-{name}", self.log(self.P, name)
        where.mkdir()
        env |= {"PARE_GUARD_DRAFT": where, "PARE_GUARD_LOG": log} if old else {"EVIS_CLANG_GUARD": "draft", "EVIS_SURVEY": where, "EVIS_SURVEY_ENGINES": "clang_guard", "EVIS_LOG": log}
        out = self.opt(source(), self.P, name, **env)
        found = list((where if old else where / "clang_guard").glob("*.json"))
        self.assertEqual(len(found), 1)
        return json.loads(found[0].read_text()), out, {r["loop"]: r for r in lines(log)}

    @staticmethod
    def entries(draft, out):
        """What the prover would say: the pointers, all of which the guard compares with everything that is written."""
        made = []
        for x in draft["loops"]:
            head = re.search(rf"^define [^\n]*@{re.escape(x['fast'])}\((.*?)\) ", out.read_text(), re.M)[1]
            pointers = [i for i, a in enumerate(head.split(", ")) if a.startswith("ptr")]
            made.append({"id": x["id"], "module_sha256": draft["module"], "function": x["function"], "header": x["header_block"], "draft_sha256": x["digest"], "noalias": pointers,
                         "proof": "bitwuzla+z3:by hand"})
        return made

    def test_draft(self):
        d, out, said = self.draft("draft")
        self.assertEqual({x["id"] for x in d["loops"]}, {"invert#0", "blend#0"})
        self.assertEqual({k for k, r in said.items() if r["action"] == "drafted"}, {"invert#0", "blend#0"})
        self.assertEqual(said["only_reads#0"]["why"], "the loop writes nothing")
        self.assertIn("LLVM tests such loops by itself", said["plain#0"]["why"])
        new = functions(out)
        for x in d["loops"]:
            self.assertGreater(x["tests"], 0)
            self.assertIn(f"@{x['fast']}(", new[x["function"]])
            self.assertNotRegex(new[x["fast"]].split("\n")[0], "noalias|evis-outlined")
        self.assertEqual(guard_results(library(out)), guard_results(library(self.native(self.P))))

    def finished(self, name, entries, **env):
        log = self.log(self.P, name)
        out = self.opt(source(), self.P, name, EVIS_PLAN=plan(f"{type(self).__name__}-{name}", stage0_clang_guards=entries), EVIS_CLANG_GUARD="plan", EVIS_LOG=log, **env)
        return out, {r["loop"]: r for r in lines(log, engine="clang_guard")}

    def test_finish(self):
        d, drafted, _ = self.draft("for-plan")
        out, said = self.finished("plan", self.entries(d, drafted))
        self.assertEqual({k: r["action"] for k, r in said.items()}, {"invert#0": "guarded", "blend#0": "guarded"})
        new, native = functions(out), functions(self.native(self.P))
        self.assertFalse([f for f in new if ".pare.guard." in f])  # the test stands in the function itself now
        for f in ("invert", "blend"):
            fast = new[f"{f}.pare.fast.0"]
            self.assertIn("noalias", fast.split("\n")[0])
            self.assertRegex(fast, r"<\d+ x i\d+>")
            self.assertNotRegex(native[f], r"<\d+ x i\d+>")
        self.assertEqual(differ(native, new), {"invert", "blend"})
        self.assertEqual(guard_results(library(out)), guard_results(library(self.native(self.P))))

    def test_the_copy_is_open_to_the_other_engines(self):
        """In one run: the guards first, and then the survey of the hints sees the finished copies, without the mark that would keep the engines away."""
        d, drafted, _ = self.draft("for-others")
        where = WORK / f"{type(self).__name__}-others"
        out, _ = self.finished("others", self.entries(d, drafted), EVIS_SURVEY=where, EVIS_SURVEY_ENGINES="hints")
        seen = {r["function"]: r for f in (where / "hints").glob("*.jsonl") for r in lines(f)}
        self.assertLessEqual({"invert.pare.fast.0", "blend.pare.fast.0"}, set(seen))
        self.assertEqual([len(seen[f"{f}.pare.fast.0"]["loops"]) for f in ("invert", "blend")], [1, 1])
        self.assertNotIn("evis-outlined", out.read_text())

    def test_what_does_not_fit_is_left_alone(self):
        d, drafted, _ = self.draft("for-wrong")
        entries, native = self.entries(d, drafted), self.native(self.P).read_text()
        for name, change, why in (("module", {"module_sha256": "ab" * 32}, "the plan was proved for another module"), ("draft", {"draft_sha256": "ab" * 32}, "this is not the draft that was proved"),
                                  ("number", {"noalias": [0, 99]}, "no such parameter"), ("negative", {"noalias": [-1]}, "no such parameter")):
            out, said = self.finished(f"wrong-{name}", [{**e, **change} for e in entries])
            if name == "negative":
                self.assertIn({r["why"] for r in said.values()}, (set(), {why}))
            else:
                self.assertEqual({r["why"] for r in said.values()}, {why})
            self.assertEqual(out.read_text(), native, name)

    def test_a_broken_copy_is_noticed_and_nothing_is_touched(self):
        d, drafted, _ = self.draft("for-fault")
        out, said = self.finished("fault", self.entries(d, drafted), EVIS_FAULT_INJECT=1)
        self.assertEqual({r["why"] for r in said.values()}, {"LLVM does not accept the result"})
        self.assertEqual(out.read_text(), self.native(self.P).read_text())

    def test_old_names(self):
        """PARE_GUARD_* give the same drafts, and a plan as apart_guard.py writes it finishes them."""
        d, drafted, _ = self.draft("old-draft", old=True, PARE_GUARD_ALL=1)
        self.assertLessEqual({"invert#0", "blend#0", "plain#0"}, {x["id"] for x in d["loops"]})  # the last one because of ALL
        loops = [{"id": e["id"], "digest": e["draft_sha256"], "noalias": e["noalias"], "proof": "ef" * 32} for e in self.entries(d, drafted)]
        text = d["module"] + "\n" + "".join(" ".join([x["id"], x["digest"], x["proof"], *map(str, x["noalias"])]) + "\n" for x in loops)
        path, log = WORK / f"{type(self).__name__}-old.json", self.log(self.P, "old")
        path.write_text(json.dumps({"version": 1, "module": d["module"], "digest": hashlib.sha256(text.encode()).hexdigest(), "loops": loops}))
        out = self.opt(source(), self.P, "old", PARE_GUARD_PLAN=path, PARE_GUARD_LOG=log, PARE_GUARD_ALL=1)
        self.assertEqual({r["loop"] for r in lines(log, action="guarded")}, {x["id"] for x in loops})
        self.assertEqual(guard_results(library(out)), guard_results(library(self.native(self.P))))
        self.assertEqual(lane_results(library(out)), lane_results(library(self.native(self.P))))


class LikeTheOldPlugins(Case):
    """The same orders, by the old names, to the plugins that this is a port of. What comes out is the same text."""

    def both(self, ll, pipeline, name, logs, **env):
        out = {}
        for kind in ("old", "plain"):
            files = {k: WORK / f"like-{pipeline[:3]}-{name}-{kind}-{k}" for k in logs}
            out[kind] = opt(kind, ll, pipeline, f"like-{pipeline[:3]}-{name}-{kind}", **env, **files), files
        return out["old"], out["plain"]

    @everywhere
    def test_hints(self, p):
        records = {}
        for kind in ("old", "plain"):
            where = WORK / f"like-{p[:3]}-record-{kind}"
            where.mkdir()
            opt(kind, before(p), p, f"like-{p[:3]}-record-{kind}-out", PARE_HINTS_RECORD=where)
            records[kind] = {r["function"]: r for f in where.glob("record-*.jsonl") for r in lines(f)}
        self.assertEqual(records["old"], {f: {k: v for k, v in r.items() if k != "hook"} for f, r in records["plain"].items()})
        path = old_manifest(WORK / f"like-{p[:3]}.json", true_hints(records["plain"]))
        # HGP-01 fixed unsound bit-assume emission in evis_hints.cpp (legacy pare_hints.cpp still has it, so skip legacy assume parity).
        for name, env in (("hints", {}), ("bare", {"PARE_HINTS_CLEANUP": 0}), ("early", {"PARE_HINTS_VECTOR": "early"}), ("fault", {"PARE_HINTS_FAULT": 1}),
                          ("words", {"PARE_HINTS_ANTISLP_WORDS": 1})):
            (old, a), (new, b) = self.both(before(p), p, name, ("PARE_HINTS_STATS", "PARE_HINTS_ANTISLP_LOG"), PARE_HINTS_FILE=path, **env)
            self.assertEqual(old.read_text().replace("pare_table", "evis_table"), new.read_text(), name)
            strip = lambda f: [{k: v for k, v in r.items() if k not in ("engine", "entry", "ir_sha256", "crossings", "many_crossings", "packed_64", "packed_32", "lanes_32", "loop_carried_32", "veto_reason")} for r in lines(f)]  # noqa: E731
            for k in a:
                self.assertEqual(strip(a[k]), strip(b[k]), (name, k))

    def test_drafts(self):
        """The same guards and copies. The hashes differ, since the copy is moved out by another function now, which aligns it."""
        out = []
        for kind in ("old", "plain"):
            where = WORK / f"like-guard-{kind}"
            where.mkdir()
            ll = opt(kind, source(), "default<O3>", f"like-guard-{kind}-out", PARE_GUARD_DRAFT=where, PARE_GUARD_ALL=1, PARE_HINTS_ANTISLP=0)  # which the old one does unless told not to
            (d,) = (json.loads(f.read_text()) for f in where.glob("*.json"))
            for x in d["loops"]:
                del x["digest"]
            out.append((d, {f: re.sub(r"sub i64 0, %", "sub i64 %, %", re.sub(r"icmp u[gl]e i64 %, %", "icmp u_e i64 %, %", re.sub(r"\band i1 %\S+, %\S+", "and", "\n".join(sorted(re.sub(r"%[\w.]+|#\d+|!\d+", "%", t.split("{", 1)[1]).splitlines()))))) for f, t in functions(ll).items()}))
        self.assertGreater(len(out[0][0]["loops"]), 2)
        self.assertEqual(out[0][0], out[1][0])
        self.assertEqual(set(out[0][1]), set(out[1][1]))


class HintsSanitized(Hints):
    KIND = "asan"


class TraceSanitized(Trace):
    KIND = "asan"


class AntiSlpSanitized(AntiSlp):
    KIND = "asan"


class ClangGuardSanitized(ClangGuard):
    KIND = "asan"


if __name__ == "__main__":
    ct.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE: a crash is not written to disk, which can stall WSL
    if sys.argv[1:2] == ["--build"]:
        for k in sys.argv[2:] or ("plain", "asan", "old"):
            print(plugin(k))
    else:
        unittest.main()

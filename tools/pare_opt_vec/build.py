"""Builds with and without the safe prefixes of llvm-plugin/evis/evis_seq_vec_prefix.cpp, which is a part of libevis.so.

The engine was a plugin of its own first, llvm-plugin/pare_vec_prefix.cpp. As long as build_vec_prefix.sh is there that one is loaded, since
tools/test_pare_opt_vec.py looks for the names that it gives to functions. EVIS_USE_LIBEVIS=1 asks for libevis.so, and so does a checkout without
that script. Both listen to the same variables and write the same log. EVIS_PLUGIN names another libevis.so.

Every arm gets the same command line, the plugin included, because Cargo and rustc put the flags into the names of symbols. What an arm
does is decided by environment variables alone:

  native   the plugin is loaded and does nothing
  survey   the plugin only looks, and writes what it could do
  vec      the safe prefixes, in functions of their own
  all      also those that LLVM does not turn into vector code
  c        like vec, with the C calling convention
"""
import ctypes
import functools
import hashlib
import os
import resource
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [p for p in (str(ROOT / "tools"), str(ROOT / "tools/pare_bench")) if p not in sys.path]
OUT = ROOT / "target/pare-vec-prefix"
FLAGS = ["-Copt-level=3", "-Ctarget-cpu=x86-64-v3"]
LEGACY, EVIS = ROOT / "llvm-plugin/build_vec_prefix.sh", ROOT / "llvm-plugin/build_evis.sh"
FAST = ("pare.fast", "evis.fast")  # what the older plugin and libevis.so call the functions that they make
SAYS = ("pare_vec_prefix:", "seq_vec_prefix:")  # and how they begin when they complain
SOURCES = ("pare_vec_prefix.cpp", "evis_seq_vec_prefix.cpp")
GATE = ("EVIS_SLOT", "EVIS_WORKERS", "PARE_WORKERS", "PARE_JOBS", "PARE_BUILD_JOBS", "PARE_MAX_CPU_SLOTS")  # who may use how many processors: that steers no plugin
ARMS = {"native": {}, "vec": {"PARE_VEC": "1"}, "all": {"PARE_VEC": "1", "PARE_VEC_SCALAR": "1"}, "c": {"PARE_VEC": "1", "PARE_VEC_CC": "c"}, "survey": {}}


def isolate():
    """For everything that starts others: a crash is not written to disk, which can stall WSL."""
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def libevis():
    """Whether the engine comes from libevis.so. If the older plugin is asked for and cannot be built any more, that is an error."""
    asked = os.environ.get("EVIS_USE_LIBEVIS")
    if asked == "0" and not LEGACY.is_file():
        raise SystemExit(f"EVIS_USE_LIBEVIS=0 asks for the older plugin, and this checkout has no {LEGACY.name} any more")
    return asked != "0" if asked else not LEGACY.is_file()


@functools.lru_cache(None)
def _built(script):
    r = subprocess.run(["bash", script], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{script.name}: the plugin does not build\n" + r.stderr[-3000:])
    return str(Path(r.stdout.strip()).resolve())


def plugin():
    """Path of the plugin, built if its source changed."""
    if not libevis():
        return _built(LEGACY)
    named = os.environ.get("EVIS_PLUGIN")
    if named and not Path(named).is_file():
        raise SystemExit(f"EVIS_PLUGIN: {named} is not there")
    return str(Path(named).resolve()) if named else _built(EVIS)


def stamp(so):
    """Use the build key, or hash the library for an externally supplied plugin."""
    key = Path(f"{so}.key")
    return key.read_text() if key.is_file() else hashlib.sha256(Path(so).read_bytes()).hexdigest()


def is_fast(function):
    return any(x in function for x in FAST)


def environment(arm, log=None, **more):
    """Without anything that would steer the plugins or rustc. libevis.so has all engines, and each listens to its own variables. What the
    plugin says goes to `log`."""
    env = {k: v for k, v in os.environ.items() if (k.startswith(GATE) or not k.startswith(("PARE_", "EVIS_"))) and k not in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "RUSTC_WRAPPER")}
    env.update(ARMS[arm], CARGO_INCREMENTAL="0", CARGO_BUILD_JOBS="1")
    if log and arm != "native":
        Path(log).unlink(missing_ok=True)
        env["PARE_VEC_SURVEY" if arm == "survey" else "PARE_VEC_LOG"] = str(log)
    return {**env, **more}


def rustc(source, out, arm, log=None, options=(), **more):
    """Compile one file. Returns what rustc said."""
    cmd = ["rustc", "--edition=2021", *FLAGS, "-Ccodegen-units=1", f"-Zllvm-plugins={plugin()}", *options, str(source), "-o", str(out)]
    r = subprocess.run(cmd, env=environment(arm, log, **more), capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if r.returncode:
        raise RuntimeError(f"rustc failed ({arm}):\n{r.stderr[-4000:]}")
    return r.stderr


def fresh(path):
    """An empty folder of ours. Refuses anything outside target/pare-vec-prefix."""
    path = Path(path).resolve()
    if OUT.resolve() not in path.parents:
        raise SystemExit(f"{path} is not a work folder")
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)
    return path

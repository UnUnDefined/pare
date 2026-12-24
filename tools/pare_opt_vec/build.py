"""Builds with and without llvm-plugin/pare_vec_prefix.cpp.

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
ARMS = {"native": {}, "vec": {"PARE_VEC": "1"}, "all": {"PARE_VEC": "1", "PARE_VEC_SCALAR": "1"}, "c": {"PARE_VEC": "1", "PARE_VEC_CC": "c"}, "survey": {}}


def isolate():
    """For everything that starts others: a crash is not written to disk, which can stall WSL."""
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


@functools.lru_cache(None)
def plugin():
    r = subprocess.run(["bash", ROOT / "llvm-plugin/build_vec_prefix.sh"], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit("the plugin does not build\n" + r.stderr[-3000:])
    return str(Path(r.stdout.strip()).resolve())


def environment(arm, log=None, **more):
    """Without anything that would steer the plugins or rustc. What the plugin says goes to `log`."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("PARE_VEC") and k not in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "RUSTC_WRAPPER")}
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

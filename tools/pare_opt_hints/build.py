"""The two compiler runs that hints need, for one source file or a Cargo project.

  1. record   both plugins only look: libpare_contract.so writes contracts, libpare_hints.so fingerprints of the same functions
  2. hints    libpare_hints.so applies the manifest that planner.py made of them

Every run gets the same command line, plugins included, because Cargo and rustc put the flags into the names of symbols. What a run
does is decided by environment variables alone. In the arms `idle` and `native` nothing is asked of the plugins, or they are not there.
"""
import ctypes
import functools
import os
import resource
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = {"CALLS": 1, "UNDEF": 1, "FLOAT": 1, "BLOCKS": 1, "ACYCLIC": 400, "FUNCTION": 1}  # what the contract plugin is asked for
ARMS = ("native", "idle", "record", "placebo", "facts", "hints", "assume", "bare", "force", "early", "trace", "antislp", "words")
ALONE = ("antislp", "words", "hints")  # where LLVM may not pack 64-bit multiplications. The other arms are there to be compared with, so they say no


@functools.lru_cache(None)
def plugins():
    """(contract plugin, hint plugin), built if necessary."""
    build = lambda s: subprocess.run(["bash", ROOT / "llvm-plugin" / s], capture_output=True, text=True, check=True).stdout.strip()  # noqa: E731
    return tuple(str(Path(build(s)).resolve()) for s in ("build.sh", "build_hints.sh"))


def isolate():
    """For everything that starts others: a crash is not written to disk, which can stall WSL."""
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def flags(arm):
    return [] if arm == "native" else [f"-Zllvm-plugins={p}" for p in plugins()]


def clean():
    """The environment without anything that would steer the plugins or rustc."""
    return {k: v for k, v in os.environ.items() if not k.startswith("PARE_") and k not in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "RUSTC_WRAPPER")}


def environment(arm, work, manifest=None):
    """`work` receives what the plugins write: contracts/, record/ or stats.jsonl.

      placebo   the functions that have hints are simplified once more, and no hint is applied
      hints     the hints, and the functions simplified once more
      facts     only the hints without a condition, no second copies of loops
      assume    the same, with an llvm.assume where a branch was
      bare      the hints alone
      force     the hints, and LLVM's vectorizer has to take the loops without panics, whatever it thinks of the cost
      early     the same, and the vectorizer, LICM and the unroller run on these loops right after the hints
      trace     the hints, and trace.jsonl says what became of each of these loops. Not for measuring
      antislp   no manifest. 64-bit multiplications stay out of vectors where the processor cannot multiply those. `hints` does that as well
      words     the same, and 32-bit multiplications too"""
    env, work = clean(), Path(work)
    if arm != "native":
        env.update(PARE_HINTS_ANTISLP=str(int(arm in ALONE)), PARE_HINTS_ANTISLP_WORDS=str(int(arm == "words")))
    if arm in ALONE:
        work.mkdir(parents=True, exist_ok=True)
        (work / "antislp.jsonl").unlink(missing_ok=True)
        env["PARE_HINTS_ANTISLP_LOG"] = str(work / "antislp.jsonl")
    if arm == "record":
        for d in ("contracts", "record"):
            shutil.rmtree(work / d, ignore_errors=True)
            (work / d).mkdir(parents=True)
        env.update(PARE_CONTRACT_OUT=str(work / "contracts"), PARE_HINTS_RECORD=str(work / "record"), **{f"PARE_CONTRACT_{k}": str(v) for k, v in CONTRACT.items()})
    elif arm not in ("native", "idle", "antislp", "words"):
        work.mkdir(parents=True, exist_ok=True)
        for f in ("stats.jsonl", "trace.jsonl"):
            (work / f).unlink(missing_ok=True)
        env.update(PARE_HINTS_FILE=str(manifest), PARE_HINTS_STATS=str(work / "stats.jsonl"))
        env.update({"placebo": {"PARE_HINTS_PLACEBO": "1"}, "facts": {"PARE_HINTS_VERSIONS": "0"}, "assume": {"PARE_HINTS_ASSUME": "1"}, "bare": {"PARE_HINTS_CLEANUP": "0"},
                    "force": {"PARE_HINTS_VECTOR": "force"}, "early": {"PARE_HINTS_VECTOR": "early"}, "trace": {"PARE_HINTS_TRACE": str(work / "trace.jsonl")}}.get(arm, {}))
    return env


def rustc(source, out, arm, work, manifest=None, options=(), more=None):
    """Compile one file. Returns what rustc said."""
    cmd = ["rustc", "--edition=2021", "-Copt-level=3", "-Ctarget-cpu=x86-64-v3", "-Ccodegen-units=1", *flags(arm), *options, str(source), "-o", str(out)]
    r = subprocess.run(cmd, env={**environment(arm, work, manifest), **(more or {})}, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if r.returncode:
        raise RuntimeError(f"rustc failed ({arm}):\n{r.stderr[-4000:]}")
    return r.stderr

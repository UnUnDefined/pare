"""Engine A of libevis.so from Python: the built plugin, the copy kernel in its source, surveys, and the plan file."""
import functools
import hashlib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from pare_opt_x86 import kernels as seq  # noqa: E402

EVIS = ROOT / "llvm-plugin/evis"
SOURCE = EVIS / "evis_vec_symbolic.cpp"
# What `evisVecSourceKey` is made of, in this order: evis_digests.h. Behind them build_evis.sh puts what else there is of Engine A, by name.
VEC_SOURCES = ("evis_vec.h", "evis_vec.cpp", "evis_vec_symbolic.cpp", "evis_vec_pixel.cpp", "evis_common.h", "evis_loop_utils.cpp")
LLVM = Path.home() / ".cache/pare-llvm-23.1-headers/rust-dev/bin"
WIDTHS = (4, 8, 16, 32)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def computed_digest():
    """What build_evis.sh makes of the sources as they are now: a line "<name> <hash>" for each, with the word absent for one that is missing."""
    more = sorted(f.name for f in (*EVIS.glob("evis_vec*.cpp"), *EVIS.glob("evis_vec*.inc"), *EVIS.glob("evis_vec_ir.h")) if f.name not in VEC_SOURCES)
    line = lambda f: f"{f.name} {hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else 'absent'}\n"  # noqa: E731
    return sha("".join(line(EVIS / n) for n in (*VEC_SOURCES, *more)))


def evis_digest():
    """The same number as `evisVecSourceKey` in libevis.so: from the file that build_evis.sh has compiled into it, or computed if there is none."""
    built = Path(os.environ.get("EVIS_PLUGIN") or ROOT / "target/evis/libevis.so").parent / "obj/gen/evis_digests.cpp"
    found = re.search(r'evisVecSourceKey\(\)[^"]*"([0-9a-f]{64})"', built.read_text()) if built.exists() else None
    return found[1] if found else computed_digest()


# The plan cache follows the checkout even before the next build.
digest = computed_digest


@functools.lru_cache(None)
def copy_text():
    """The exact assembly that libevis.so uses for a copy."""
    found = re.search(r'^static const char kCopy\[\] = R"pare\((.*?)\)pare";', SOURCE.read_text(), re.M | re.S)
    if not found:
        raise SystemExit(f"no kCopy in {SOURCE}")
    return found[1]


plugin = seq.plugin


def survey(folder):
    """The modules of a survey, each with the path of its blocks."""
    expected = evis_digest()
    for path in sorted(Path(folder).glob("*.json")):
        m = json.loads(path.read_text())
        if m["kernels"] != expected:
            raise SystemExit(f"{path} was written by another version of the plugin")
        m["blocks"] = path.with_suffix(".ll")
        yield m


# -- the plan file ----------------------------------------------------------------------------------------------------

def seal(entry):
    """The digest of an entry, over everything else in it. `canonical` in the plugin writes the same lines."""
    return sha("".join(sorted(f"{k}={v}\n" for k, v in entry.items() if k != "digest")))


def write_plan(path, entries):
    """Intermediate format consumed by evis_opt.adapters.from_x86_ext."""
    entries = [{**e, "digest": seal(e)} for e in entries]
    key = digest()
    top = sha(key + "\n" + "".join(e["digest"] + "\n" for e in entries))
    Path(path).write_text(json.dumps({"version": 1, "kernels": key, "digest": top, "entries": entries}, indent=1))


def write_evis_plan(path, entries):
    """For direct compilation, use the unified schema and the fingerprints from EVIS_SURVEY."""
    from evis_opt import plan_schema
    lowering = []
    for e in entries:
        hook = e.get("hook", "optimizer_early")
        lowering.append({"id": f"{e['function']}#{hook}#{e['header']}", "engine": "vec", "kind": "vec_" + e["kind"],
                         "function": e["function"], "region": e["region"], "hook": hook, "ir_sha256": e["ir"], "header": e["header"],
                         "priority": 1, "params": {"lanes": e["lanes"], "turn_sha256": e["turn"]}, "proof": e["proof"]})
    plan_schema.write_plan(path, plan_schema.build_plan({"stage2_lowering": lowering}, evis_digest(), seq.evis_digest()))

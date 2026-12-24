"""llvm-plugin/pare_x86_ext.cpp and Engine A of libevis.so from Python: the built plugin, the copy kernel in its source, surveys, and the plan file."""
import functools
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

SOURCE = ROOT / "llvm-plugin/pare_x86_ext.cpp"
EVIS = ROOT / "llvm-plugin/evis"
_ENGINE_A = [f for f in (EVIS / "evis_vec_kernels.inc", EVIS / "evis_vec_symbolic.cpp", EVIS / "evis_vec_lower.cpp") if f.exists()]
EVIS_COPY_SOURCE = next((f for f in _ENGINE_A if " kCopy[] = " in f.read_text()), _ENGINE_A[0] if _ENGINE_A else SOURCE)  # without one, `copy_text` complains
# What `evisVecSourceKey` is made of, in this order: evis_digests.h. Behind them build_evis.sh puts what else there is of Engine A, by name.
VEC_SOURCES = ("evis_vec.h", "evis_vec.cpp", "evis_vec_symbolic.cpp", "evis_vec_pixel.cpp", "evis_common.h", "evis_loop_utils.cpp")
LLVM = Path.home() / ".cache/pare-llvm-23.1-headers/rust-dev/bin"
WIDTHS = (4, 8, 16, 32)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def digest():
    """The same number as `kernelDigest` in the plugin: a plan belongs to one version of its source."""
    return sha(hashlib.sha256(SOURCE.read_bytes()).hexdigest())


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


def accepts_digest(h):
    """Whether a survey with this digest is from the old plugin or from libevis.so, as they are here."""
    return h in (digest(), evis_digest())


@functools.lru_cache(None)
def copy_text():
    """The text of the copy kernel. Both plugins have it, and what is proved about it is used for both, so it has to be one text."""
    of = lambda f: re.search(r'^static const char kCopy\[\] = R"pare\((.*?)\)pare";', f.read_text(), re.M | re.S)  # noqa: E731
    texts = {f.name: found[1] if (found := of(f)) else None for f in (EVIS_COPY_SOURCE, SOURCE) if f.exists()}
    if None in texts.values() or len({" ".join(t.split()) for t in texts.values()}) != 1:
        raise SystemExit(f"not one kCopy in {' and '.join(texts)}")
    return texts[EVIS_COPY_SOURCE.name]


@functools.lru_cache(None)
def plugin(folder=None, sanitize=False):
    """Path of the plugin, built if its source changed."""
    r = subprocess.run(["env", f"SANITIZE={int(sanitize)}", "bash", str(ROOT / "llvm-plugin/build_x86_ext.sh"), *([str(folder)] if folder else [])], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stderr[-4000:])
    if r.stderr.strip():
        raise SystemExit("the plugin does not build without warnings:\n" + r.stderr[-4000:])
    return r.stdout.strip()


def survey(folder):
    """The modules of a survey, each with the path of its blocks."""
    for path in sorted(Path(folder).glob("*.json")):
        m = json.loads(path.read_text())
        if not accepts_digest(m["kernels"]):
            raise SystemExit(f"{path} was written by another version of the plugin")
        m["blocks"] = path.with_suffix(".ll")
        yield m


# -- the plan file ----------------------------------------------------------------------------------------------------

def seal(entry):
    """The digest of an entry, over everything else in it. `canonical` in the plugin writes the same lines."""
    return sha("".join(sorted(f"{k}={v}\n" for k, v in entry.items() if k != "digest")))


def write_plan(path, entries):
    entries = [{**e, "digest": seal(e)} for e in entries]
    top = sha(digest() + "\n" + "".join(e["digest"] + "\n" for e in entries))
    Path(path).write_text(json.dumps({"version": 1, "kernels": digest(), "digest": top, "entries": entries}, indent=1))

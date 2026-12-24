"""llvm-plugin/pare_x86_ext.cpp from Python: the built plugin, the copy kernel in its source, surveys, and the plan file."""
import functools
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

SOURCE = ROOT / "llvm-plugin/pare_x86_ext.cpp"
LLVM = Path.home() / ".cache/pare-llvm-23.1-headers/rust-dev/bin"
WIDTHS = (4, 8, 16, 32)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def digest():
    """The same number as `kernelDigest` in the plugin: a plan belongs to one version of its source."""
    return sha(hashlib.sha256(SOURCE.read_bytes()).hexdigest())


@functools.lru_cache(None)
def copy_text():
    return re.search(r'^static const char kCopy\[\] = R"pare\((.*?)\)pare";', SOURCE.read_text(), re.M | re.S)[1]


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
        if m["kernels"] != digest():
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

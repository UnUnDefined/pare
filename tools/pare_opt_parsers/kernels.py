"""The assembly for parsers, read from the source of the plugin, and the format of its plans. The source is llvm-plugin/evis/evis_seq_kernels.inc, as in
pare_opt_x86/kernels.py. pare_x86_parsers.cpp has the same texts."""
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

from pare_opt_x86 import kernels as lower  # noqa: E402

EVIS_SOURCE = lower.EVIS_SOURCE
EVIS_SEQ_CPP = ROOT / "llvm-plugin/evis/evis_seq.cpp"
LEGACY_SOURCE = ROOT / "llvm-plugin/pare_x86_parsers.cpp"
SOURCE = EVIS_SOURCE if EVIS_SOURCE.exists() else LEGACY_SOURCE
CLASSES = (*lower.CLASSES, "nib")


@functools.lru_cache(None)
def texts():
    """name -> assembly text, with the classes that both plugins use. The copy has two names: kCopy in pare_x86_parsers.cpp, kParserCopy in libevis.so."""
    t = {**lower.texts(), **dict(re.findall(r'^static const char (k\w+)\[\] = R"pare\((.*?)\)pare";', SOURCE.read_text(), re.M | re.S))}
    copy = t["kParserCopy"] if "kParserCopy" in t else t["kCopy"]
    return {**t, "kCopy": copy, "kParserCopy": copy}


@functools.lru_cache(None)
def digest():
    """The same number as `digest` in pare_x86_parsers.cpp and `legacySeqParsersDigest` in libevis.so."""
    version = re.search(r'kClass_nib \+ "([^"]+)"', (EVIS_SEQ_CPP if EVIS_SEQ_CPP.exists() else LEGACY_SOURCE).read_text()).group(1)
    t = texts()
    text = t["kRun"] + t["kCopy"] + t["kClass_nib"] + version + "".join(f"{c}:{t['kClass_' + c]}" for c in lower.CLASSES)
    return hashlib.sha256(text.encode()).hexdigest()


evis_digest = lower.evis_digest  # one for all of Engine B


def accepts_digest(h):
    """Whether a survey with this digest was made with the kernels that are proved here, by the old plugin or by libevis.so."""
    return h is not None and h in (digest(), evis_digest())


def run_text(name):
    return texts()["kRun"].replace("@CLASS@", texts()["kClass_" + name])


def plugin(out=None, *flags, use_evis=None):
    """Path of libevis.so. With EVIS_USE_LIBEVIS=0, or if a build of its own is asked for, that of the old plugin, built if its source changed."""
    if out is None and not flags and (so := lower.libevis(use_evis)):
        return so
    r = subprocess.run(["bash", ROOT / "llvm-plugin/build_x86_parsers.sh", *([out] if out else []), *flags], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stderr[-4000:])
    return r.stdout.strip()


def tables(idle):
    """(class, tables of 16 bytes) of the cheapest kernel that skips exactly the bytes in `idle`."""
    idle = frozenset(idle)
    stops = sorted(set(range(256)) - idle)
    if len(stops) > 1 and stops[-1] < 128 and len({x & 15 for x in stops}) == len(stops):
        row = [(n + 1) & 15 for n in range(16)]  # a byte with another low half: never equal to one that looks here
        for x in stops:
            row[x & 15] = x
        return "nib", [bytes(row)]
    return lower.tables(idle)


def skipped(name, rows):
    """The set of bytes that a class and its tables skip: `skipsByte` of the plugin once more."""
    if name == "nib":
        return frozenset(b for b in range(256) if (rows[0][b & 15] if b < 128 else 0) != b)
    return lower.skipped(name, rows)


seal = lower.seal


def write_plan(path, entries):
    entries = [{**e, "digest": seal(e)} for e in entries]
    top = hashlib.sha256((digest() + "\n" + "".join(e["digest"] + "\n" for e in entries)).encode()).hexdigest()
    Path(path).write_text(json.dumps({"version": 1, "kernels": digest(), "digest": top, "entries": entries}, indent=1))

"""Parser kernels and plans for the sequential engine of libevis.so."""
import functools
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from pare_opt_x86 import byte_class, kernels as lower  # noqa: E402

SOURCE = lower.SOURCE
EVIS_SEQ_CPP = ROOT / "llvm-plugin/evis/evis_seq.cpp"
CLASSES = (*lower.CLASSES, "nib")


@functools.lru_cache(None)
def texts():
    """The parser copy also goes by kCopy in the proof code."""
    t = lower.texts()
    return {**t, "kCopy": t["kParserCopy"]}


@functools.lru_cache(None)
def digest():
    """The same number as `legacySeqParsersDigest` in libevis.so."""
    version = re.search(r'kClass_nib \+ "([^"]+)"', EVIS_SEQ_CPP.read_text()).group(1)
    t = texts()
    text = t["kRun"] + t["kCopy"] + t["kClass_nib"] + version + "".join(f"{c}:{t['kClass_' + c]}" for c in lower.CLASSES)
    return hashlib.sha256(text.encode()).hexdigest()


evis_digest = lower.evis_digest  # one for all of Engine B


def accepts_digest(h):
    """Whether a survey with this digest was made with the kernels that are proved here, in either supported survey format."""
    return h is not None and h in (digest(), evis_digest())


def run_text(name):
    return texts()["kRun"].replace("@CLASS@", texts()["kClass_" + name])


plugin = lower.plugin


def tables(idle):
    """(class, tables of 16 bytes) of the cheapest kernel that skips exactly the bytes in `idle`."""
    return byte_class.choose("parsers", idle)


skipped = byte_class.skipped


seal = lower.seal


def write_plan(path, entries):
    entries = [{**e, "digest": seal(e)} for e in entries]
    top = hashlib.sha256((digest() + "\n" + "".join(e["digest"] + "\n" for e in entries)).encode()).hexdigest()
    Path(path).write_text(json.dumps({"version": 1, "kernels": digest(), "digest": top, "entries": entries}, indent=1))

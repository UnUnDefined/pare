"""The assembly of Engine B, read from the source of the plugin, so that there is only one text: llvm-plugin/evis/evis_seq_kernels.inc, which
libevis.so is built from. pare_x86_lower.cpp has the same texts, and refuses a plan if they are not the same: `digest` goes over all of them."""
import contextlib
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

EVIS_SOURCE = ROOT / "llvm-plugin/evis/evis_seq_kernels.inc"
EVIS_BUILD = ROOT / "llvm-plugin/build_evis.sh"
LEGACY_SOURCE = ROOT / "llvm-plugin/pare_x86_lower.cpp"
SOURCE = EVIS_SOURCE if EVIS_SOURCE.exists() else LEGACY_SOURCE
CLASSES = ("low", "high", "full", "eq1", "eq2", "eq3", "range", "sign")


@functools.lru_cache(None)
def texts():
    """name -> assembly text"""
    return dict(re.findall(r'^static const char (k\w+)\[\] = R"pare\((.*?)\)pare";', SOURCE.read_text(), re.M | re.S))


def digest():
    """The same number as `kernelDigest` in pare_x86_lower.cpp and `legacySeqLowerDigest` in libevis.so."""
    t = texts()
    text = t["kScan"] + "".join(f"{c}:{t['kClass_' + c]}" for c in CLASSES) + t["kMulAcc"]
    return hashlib.sha256(text.encode()).hexdigest()


@functools.lru_cache(None)
def seq_ir_tag():
    """The version of the kernels in LLVM IR. build_evis.sh has it."""
    m = re.search(r"^SEQ_IR=(\S+)", EVIS_BUILD.read_text(), re.M)
    return m.group(1) if m else "ir-2"


@functools.lru_cache(None)
def evis_digest():
    """The same number as `evisSeqKernelDigest` in libevis.so, or None in a checkout without it."""
    return hashlib.sha256(EVIS_SOURCE.read_bytes() + seq_ir_tag().encode()).hexdigest() if EVIS_SOURCE.exists() else None


def accepts_digest(h):
    """Whether a survey with this digest was made with the kernels that are proved here, by the old plugin or by libevis.so."""
    return h is not None and h in (digest(), evis_digest())


def libevis(use_evis=None):
    """Path of libevis.so, or None if the caller or EVIS_USE_LIBEVIS=0 asks for the older plugin. EVIS_PLUGIN names another file. If it is not
    there, that is an error: proofs about the kernels of the old plugin would say nothing about those of libevis.so."""
    if not (os.environ.get("EVIS_USE_LIBEVIS", "1") != "0" if use_evis is None else use_evis):
        return None
    p = Path(os.environ.get("EVIS_PLUGIN") or ROOT / "target/evis/libevis.so")
    if not p.is_file():
        raise SystemExit(f"{p} is not there. Build it with: bash {EVIS_BUILD}")
    return str(p.resolve())


@contextlib.contextmanager
def old_plugin():
    """For whoever loads libpare_x86_lower.so. The kernels written in IR are other machine code in libevis.so, so what is proved about one
    plugin says nothing about the other. In here plans and proofs are about the old one."""
    before = os.environ.get("EVIS_USE_LIBEVIS")
    os.environ["EVIS_USE_LIBEVIS"] = "0"
    try:
        yield
    finally:
        os.environ.pop("EVIS_USE_LIBEVIS") if before is None else os.environ.__setitem__("EVIS_USE_LIBEVIS", before)


def scan_text(name):
    return texts()["kScan"].replace("@CLASS@", texts()["kClass_" + name])


def plugin(use_evis=None):
    """Path of the plugin, built if its source changed. See `libevis` for the other one."""
    if so := libevis(use_evis):
        return so
    r = subprocess.run(["bash", ROOT / "llvm-plugin/build_x86_lower.sh"], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stderr[-4000:])
    return r.stdout.strip()


# -- a set of bytes as tables ---------------------------------------------------------------------------------------

def tables(idle):
    """(class, tables of 16 bytes) of the cheapest kernel that skips exactly the bytes in `idle`."""
    idle, same = frozenset(idle), lambda x: bytes([x]) * 16
    stops = sorted(set(range(256)) - idle)
    if not idle or not stops:
        raise ValueError("nothing to look for")
    if len(stops) <= 3:
        return f"eq{len(stops)}", [same(x) for x in stops]
    if stops == list(range(128, 256)):
        return "sign", []
    first = [x for x in idle if (x - 1) % 256 not in idle]
    if len(first) == 1:
        return "range", [same(first[0]), same(len(idle) - 1)]
    upper = {x in idle for x in range(128, 256)}
    want = idle if upper == {False} else set(stops)  # what a set bit means
    row = lambda half: bytes(sum(1 << h for h in range(8) if 16 * (h + 8 * half) + lo in want) for lo in range(16))  # noqa: E731
    bits = bytes(1 << (h & 7) for h in range(16))
    out = [row(0), bits, same(15), same(0)]
    return ("low", out) if upper == {True} else ("high", out) if upper == {False} else ("full", out + [row(1), same(128)])


def skipped(name, rows):
    """The set of bytes that a class and its tables skip: `skips` of the plugin once more."""
    def skip(b):
        if name in ("low", "high", "full"):
            row = rows[0][b & 15] if b < 128 else rows[4][b & 15] if name == "full" else 0
            return bool(row & rows[1][b >> 4]) == (name == "high")
        if name == "range":
            return (b - rows[0][0]) % 256 <= rows[1][0]
        return b < 128 if name == "sign" else all(r[0] != b for r in rows)
    return frozenset(b for b in range(256) if skip(b))


# -- the plan file ----------------------------------------------------------------------------------------------------

def seal(entry):
    """The digest of an entry, over everything else in it. `canonical` in the plugin writes the same lines."""
    lines = sorted(f"{k}={v}\n" for k, v in entry.items() if k != "digest")
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def write_plan(path, entries):
    entries = [{**e, "digest": seal(e)} for e in entries]
    top = hashlib.sha256((digest() + "\n" + "".join(e["digest"] + "\n" for e in entries)).encode()).hexdigest()
    Path(path).write_text(json.dumps({"version": 1, "kernels": digest(), "digest": top, "entries": entries}, indent=1))

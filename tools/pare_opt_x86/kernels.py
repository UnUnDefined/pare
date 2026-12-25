"""Assembly and plan digests for the sequential engine of libevis.so."""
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

from pare_opt_x86 import byte_class  # noqa: E402

SOURCE = ROOT / "llvm-plugin/evis/evis_seq_kernels.inc"
EVIS_BUILD = ROOT / "llvm-plugin/build_evis.sh"
CLASSES = ("low", "high", "full", "eq1", "eq2", "eq3", "range", "sign")


@functools.lru_cache(None)
def texts():
    """name -> assembly text"""
    return dict(re.findall(r'^static const char (k\w+)\[\] = R"pare\((.*?)\)pare";', SOURCE.read_text(), re.M | re.S))


def digest():
    """The same number as `legacySeqLowerDigest` in libevis.so."""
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
    """The same number as `evisSeqKernelDigest` in libevis.so."""
    return hashlib.sha256(SOURCE.read_bytes() + seq_ir_tag().encode()).hexdigest()


def accepts_digest(h):
    """Whether a survey with this digest was made with the kernels that are proved here, in either supported survey format."""
    return h is not None and h in (digest(), evis_digest())


def plugin():
    """Use the library selected for lowering. A missing explicit override is an error."""
    named = os.environ.get("EVIS_PLUGIN")
    p = Path(named or ROOT / "target/evis/libevis.so")
    if not named and not p.is_file():
        return build_plugin()
    if not p.is_file():
        raise SystemExit(f"{p} is not there. Build it with: bash {EVIS_BUILD}")
    return str(p.resolve())


def build_plugin(out=None, sanitize=False):
    r = subprocess.run(["bash", EVIS_BUILD, *([out] if out else [])], capture_output=True, text=True,
                       env={**os.environ, "SANITIZE": str(int(sanitize))})
    if r.returncode:
        raise SystemExit(r.stderr[-4000:])
    return r.stdout.strip()


def mul_acc_symbol():
    """The COMDAT name emitted by evis_seq_lower.cpp."""
    return "evis_seq_mul_acc_" + hashlib.sha256(texts()["kMulAcc"].encode()).hexdigest()[:16]


def scan_text(name):
    return texts()["kScan"].replace("@CLASS@", texts()["kClass_" + name])


# -- a set of bytes as tables ---------------------------------------------------------------------------------------

def tables(idle):
    """(class, tables of 16 bytes) of the cheapest kernel that skips exactly the bytes in `idle`."""
    return byte_class.choose("x86", idle)


skipped = byte_class.skipped


# -- the plan file ----------------------------------------------------------------------------------------------------

def seal(entry):
    """The digest of an entry, over everything else in it. `canonical` in the plugin writes the same lines."""
    lines = sorted(f"{k}={v}\n" for k, v in entry.items() if k != "digest")
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def write_plan(path, entries):
    entries = [{**e, "digest": seal(e)} for e in entries]
    top = hashlib.sha256((digest() + "\n" + "".join(e["digest"] + "\n" for e in entries)).encode()).hexdigest()
    Path(path).write_text(json.dumps({"version": 1, "kernels": digest(), "digest": top, "entries": entries}, indent=1))

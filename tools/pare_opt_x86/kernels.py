"""The kernels of llvm-plugin/pare_x86_lower.cpp, read from the plugin's own source, so that there is only one text."""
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

SOURCE = ROOT / "llvm-plugin/pare_x86_lower.cpp"
CLASSES = ("low", "high", "full", "eq1", "eq2", "eq3", "range", "sign")


@functools.lru_cache(None)
def texts():
    """name -> assembly text"""
    return dict(re.findall(r'^static const char (k\w+)\[\] = R"pare\((.*?)\)pare";', SOURCE.read_text(), re.M | re.S))


def digest():
    """The same number as `kernelDigest` in the plugin."""
    t = texts()
    text = t["kScan"] + "".join(f"{c}:{t['kClass_' + c]}" for c in CLASSES) + t["kMulAcc"]
    return hashlib.sha256(text.encode()).hexdigest()


def scan_text(name):
    return texts()["kScan"].replace("@CLASS@", texts()["kClass_" + name])


def plugin():
    """Path of the plugin, built if its source changed."""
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

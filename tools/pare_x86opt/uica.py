"""uiCA as the cost oracle: predicted cycles per iteration of a code body."""

from functools import lru_cache
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from . import memo

ROOT = Path(__file__).resolve().parents[2]
_SALT = None


def salt():
    """The predictions depend on the tool. Its main file and its size stand for it."""
    global _SALT
    if _SALT is None:
        try:
            stat = tool().stat()
            _SALT = memo.digest("uica.v1", str(tool().resolve()), tool(), str(stat.st_size))
        except OSError:
            _SALT = b""
    return _SALT


def tool():
    return Path(os.getenv("PARE_UICA", ROOT.parent / "ext_tools/uiCA/uiCA.py"))


def available():
    return tool().is_file()


@lru_cache(maxsize=None)
def predict(code: bytes, arch: str = "RKL") -> float:
    """Steady-state cycles for one pass over `code`, treated as a loop body. The model is a
    pure function of the bytes and the microarchitecture, so its answers are kept."""
    if not code:
        return 0.0
    kept = memo.table("uica", salt()) if salt() else None
    key = arch.encode() + b":" + code
    if kept is not None:
        found = kept.get(key)
        if found is not None:
            return found
    cycles = _predict(code, arch)
    if kept is not None:
        kept.put(key, cycles)
    return cycles


def _predict(code: bytes, arch: str) -> float:
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "body.bin"
        raw.write_bytes(code)
        out = subprocess.run([sys.executable, str(tool()), str(raw), "-raw", "-arch", arch, "-TPonly"],
                             capture_output=True, text=True, timeout=120)
    if out.returncode != 0:
        raise ValueError("uiCA failed: " + out.stderr.strip()[-200:])
    cycles = float(out.stdout.strip())
    if not math.isfinite(cycles) or cycles < 0:
        raise ValueError("invalid uiCA prediction")
    return cycles

"""uiCA as the cost oracle: predicted cycles per iteration of a code body."""

from functools import lru_cache
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def tool():
    return Path(os.getenv("PARE_UICA", ROOT.parent / "ext_tools/uiCA/uiCA.py"))


def available():
    return tool().is_file()


@lru_cache(maxsize=4096)
def predict(code: bytes, arch: str = "RKL") -> float:
    """Steady-state cycles for one pass over `code`, treated as a loop body."""
    if not code:
        return 0.0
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

"""The library that the tests of the engines load: target/evis/libevis.so, or the one with ASan and UBSan beside it, made by build_evis.sh from this checkout as it is."""
import functools
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["EVIS_PLUGIN"] = str(ROOT / "target/evis/libevis.so")  # the planners read the digests that lie next to it


@functools.lru_cache(None)
def evis(sanitize=False):
    """Its path. A warning is an error. The script holds a lock while it builds, so test classes may ask for it side by side."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PARE_", "EVIS_")) and k not in ("RUSTFLAGS", "SANITIZE")}
    r = subprocess.run(["bash", str(ROOT / "llvm-plugin/build_evis.sh")], env={**env, "EVIS_BUILD_JOBS": os.environ.get("EVIS_WORKERS", "1"), "SANITIZE": str(int(sanitize))},
                       capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=900)
    if r.returncode or "warning" in r.stderr:
        raise AssertionError(r.stderr[-6000:])
    return Path(r.stdout.split()[-1])

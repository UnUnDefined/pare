"""How an entry of a proof cache is written."""

import os
from pathlib import Path
import tempfile


def publish(path: Path, data: bytes) -> None:
    """Write `data` so that a reader sees the old entry or all of the new one."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    os.replace(tmp.name, path)

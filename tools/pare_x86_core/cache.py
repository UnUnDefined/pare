"""Proof caches: where they live, what they are keyed by, how an entry is written.

An entry is valid only for the exact verifier that produced it.  `verifier_digest`
therefore covers every file of this package besides the files the caller names.
"""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
from hashlib import sha256
import os
from pathlib import Path
import tempfile
from typing import Iterable, Iterator, Union

CORE = Path(__file__).resolve().parent


def cache_root(name: str) -> Path:
    root = Path(os.getenv("PARE_CACHE", "~/.cache/pare")).expanduser().resolve() / name
    root.mkdir(parents=True, exist_ok=True)
    return root


def verifier_digest(package: Union[str, Path], names: Iterable[str], *extra: str) -> str:
    """SHA-256 over this package, `names` in the package that holds `package`, and `extra`."""
    here = Path(package).resolve().parent
    h = sha256()
    for path in sorted(CORE.glob("*.py")) + [here / n for n in names]:
        data = path.read_bytes()
        h.update(f"{path.parent.name}/{path.name}:{len(data)}\0".encode() + data)
    for text in extra:
        h.update(f"{len(text)}\0{text}".encode())
    return h.hexdigest()


@contextmanager
def locked(path: Path) -> Iterator[None]:
    """Hold an exclusive lock on `path`'s sibling `.lock` file."""
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def publish(path: Path, data: bytes) -> None:
    """Write `data` so that a reader sees the old entry or all of the new one."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    os.replace(tmp.name, path)

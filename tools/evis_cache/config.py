"""Where the shared caches are, whether they are on, the key that signs them, and which solvers their answers come from.

    EVIS_PROOF_CACHE       another directory than ~/.cache/evis-proof-cache. "0", "off", "none" or nothing at all: no cache
    EVIS_NO_PROOF_CACHE=1  no cache, whatever else is set
    EVIS_CACHE_KEY         another key file than ~/.config/evis/cache.key. $PARE_CONTRACT_CACHE_KEY is taken if this one is not set
"""
import functools
import json
import os
import secrets
import stat
from pathlib import Path

OFF, ON = ("", "0", "off", "none"), ("1", "on")
KEY_BYTES = 32


class CacheKeyError(OSError):
    """There is no key that could be trusted. A cache without one is not used."""


def _named():
    return os.environ.get("EVIS_PROOF_CACHE")


def enabled():
    return os.environ.get("EVIS_NO_PROOF_CACHE") != "1" and (_named() is None or _named().strip().lower() not in OFF)


def cache_root():
    """The directory of all shared caches. Also says where it would be if they are off."""
    name = (_named() or "").strip()
    return Path.home() / ".cache/evis-proof-cache" if name.lower() in OFF + ON else Path(name).expanduser().absolute()


def key_file():
    name = os.environ.get("EVIS_CACHE_KEY") or os.environ.get("PARE_CONTRACT_CACHE_KEY")
    return Path(name).expanduser() if name else Path.home() / ".config/evis/cache.key"


def hmac_key():
    """32 random bytes that only this user can read, made when they are first needed. Processes that start at the same time get the same ones."""
    f = key_file()
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        mine = f.with_name(f".{f.name}.{os.getpid()}.{secrets.token_hex(4)}")
        try:
            with open(os.open(mine, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as out:
                out.write(secrets.token_bytes(KEY_BYTES))
                out.flush()
                os.fsync(out.fileno())  # or a machine that stops now leaves an empty key behind, and then there is no cache until somebody looks
            os.link(mine, f)  # fails if there is one by now. So a key never changes, and nobody sees half of one
        except FileExistsError:
            pass
        finally:
            mine.unlink(missing_ok=True)
    with open(f, "rb") as given:
        about = os.fstat(given.fileno())
        key = given.read()
    if about.st_uid != os.getuid() or stat.S_IMODE(about.st_mode) & 0o077:
        raise CacheKeyError(f"{f} has to belong to this user, and nobody else may read it (chmod 600)")
    if len(key) < KEY_BYTES:
        raise CacheKeyError(f"{f} has {len(key)} bytes, {KEY_BYTES} are needed. Without the file a new key is made, and what was kept under the old one is not believed any more")
    return key


@functools.lru_cache(None)
def _solvers():
    import bitwuzla
    import z3
    try:
        from pare_contract.proof_cache import GATE_VERSION
    except ImportError:  # used without the rest of the tools
        GATE_VERSION = None
    return {"z3": z3.get_full_version(), "bitwuzla": f"{bitwuzla.version()} {bitwuzla.git_id()}", "gate": GATE_VERSION}


def solver_fingerprint(extra=None):
    """Names both solvers to the exact build, what counts as proved, and whatever else the caller says about how he asks (JSON values).
    An answer is only found again under the same fingerprint."""
    return json.dumps({**_solvers(), "options": extra or {}}, sort_keys=True, separators=(",", ":"), allow_nan=False)

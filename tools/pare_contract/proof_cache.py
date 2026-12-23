"""Results that this checker reached before, kept on disk.

Off unless `$PARE_CONTRACT_CACHE` names a directory (census.py: `--cache`). An answer is looked up by

    sha256(what was asked, canonical contract bytes, code of every checker module, solver versions, limits)

so it is only found again for the same words, judged by the same code. Change one byte of a contract, of
schema.py, verify.py, laws.py, hacks.py or any other module here, and the old answers are gone.

Every entry carries an HMAC over its key and its content, made with a key that lies outside the cache directory and that only
the owner can read. An entry that was edited, cut off, moved to another key or written by somebody else does not
match and is treated as absent: the question is asked again. This guards against damage and stale files. It does
not guard against somebody who can read that key or change this code.

"Not proved" is kept too, with the time limits as part of the key: it means "not within these limits".
"""
import fcntl
import functools
import hashlib
import hmac
import json
import os
import secrets
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
GATE_VERSION = 3  # what counts as proved. Also changes with every byte of the code, see `checker`
KEY_FILE = "PARE_CONTRACT_CACHE_KEY"  # environment variable: another place for the key


def canonical(x):
    """The one way to write a contract, or anything else made of JSON values, as bytes."""
    return json.dumps(x, sort_keys=True, separators=(",", ":")).encode()


def _versions():
    import bitwuzla
    import z3
    return [sys.version, z3.get_version_string(), getattr(bitwuzla, "__version__", None) or bitwuzla.version()]


@functools.lru_cache(None)
def checker():
    """Hash of everything that decides what counts as proved: all modules of this package and both solvers."""
    h = hashlib.sha256(repr((GATE_VERSION, _versions())).encode())
    for f in sorted(HERE.glob("*.py")):
        h.update(f"{f.name}\0".encode() + hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


class ProofCache:
    """256 append-only files. `get` and `put` take the parts of the question; what is stored is JSON."""

    def __init__(self, directory):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.secret, self.shards = self._secret(), {}  # name of a file -> [entries, how much of it was read]
        self.hits = self.misses = self.rejected = 0

    def _secret(self):
        f = Path(os.environ.get(KEY_FILE) or Path.home() / ".config/pare-contract/cache.key")
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            mine = f.with_name(f"{f.name}.{os.getpid()}")
            with open(os.open(mine, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as out:
                out.write(secrets.token_bytes(32))
            try:
                os.link(mine, f)  # whoever comes first decides
            except FileExistsError:
                pass
            mine.unlink()
        return f.read_bytes()

    def key(self, *question):
        return hashlib.sha256(canonical([checker(), *question])).hexdigest()

    def _mac(self, key, body):
        return hmac.new(self.secret, key.encode() + b"\0" + body, hashlib.sha256).hexdigest()

    def _line(self, key):
        """The last entry with this key. Other processes write too, so the end of the file is read when nothing is found."""
        shard = self.shards.setdefault(key[:2], [{}, 0])
        if key not in shard[0]:
            try:
                with open(self.dir / key[:2], "rb") as f:
                    f.seek(shard[1])
                    new = f.read()
            except FileNotFoundError:
                return None
            new = new[:new.rfind(b"\n") + 1]  # somebody may be writing the last line right now
            shard[1] += len(new)
            for line in new.split(b"\n"):
                name, _, rest = line.partition(b" ")
                if len(name) == 64:
                    shard[0][name.decode("ascii", "replace")] = rest  # looked at when somebody asks for it
        return shard[0].get(key)

    def get(self, *question):
        """What was stored for this question, or None."""
        key = self.key(*question)
        line = self._line(key)
        if line is None:
            self.misses += 1
            return None
        mac, _, body = line.partition(b" ")
        try:
            if not hmac.compare_digest(mac.decode("ascii"), self._mac(key, body)):
                raise ValueError("it was changed after it was written")
            out = json.loads(zlib.decompress(bytes.fromhex(body.decode("ascii"))))
        except (ValueError, zlib.error) as e:
            self.rejected += 1
            print(f"proof cache: entry {key[:12]} is ignored: {e}", file=sys.stderr)
            return None
        self.hits += 1
        return out

    def put(self, value, *question):
        key = self.key(*question)
        body = zlib.compress(canonical(value), 1).hex().encode()
        line = b" ".join((key.encode(), self._mac(key, body).encode(), body))
        with open(self.dir / key[:2], "ab") as f:
            fcntl.flock(f, fcntl.LOCK_EX)  # several workers may write at once
            f.write(line + b"\n")


@functools.lru_cache(4)
def _open(directory):
    return ProofCache(directory)


def current():
    """The cache in use, or None."""
    directory = os.environ.get("PARE_CONTRACT_CACHE")
    return _open(directory) if directory else None


def answer(find, *question, write=lambda x: x, read=lambda x: x, keep=lambda x: True):
    """What `find()` returns, or what it returned when the same was asked before. `write` and `read` turn it into JSON values
    and back. An exception is not an answer and is not kept, and neither is what `keep` turns down."""
    cache = current()
    if cache is None:
        return find()
    known = cache.get(*question)
    if known is not None:
        return read(known["is"])
    out = find()
    if keep(out):
        cache.put({"is": write(out)}, *question)
    return out

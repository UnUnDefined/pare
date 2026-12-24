"""Results of whole proofs, one signed JSON file for each, for all worktrees of this user.

    from evis_cache import artifact_cache
    what = ["copy", sha256_of_the_assembled_kernel, sha256_of_the_code_that_proves, config.solver_fingerprint()]
    known = artifact_cache.get("x86-ext", what)
    if known is None:
        known = prove(...)
        artifact_cache.put("x86-ext", what, known)

Unlike smt_cache, this one believes the caller: everything that has a say in the result has to be part of `key_obj`. What is left out there can make an old
result look like a new one.

A file is written next to its place and then renamed, so it is there as a whole or not at all, and readers need no lock. It carries an HMAC over
its kind, its key, the question and the value. One that was edited, cut off or moved to another name counts as `rejected` and as not there.
"""
import functools
import hashlib
import hmac
import json
import math
import re
import sys
from pathlib import Path

from . import config
from .smt_cache import write_atomic
from .types import CacheStats

SCHEMA = "evis-artifact-v1"
KIND = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,63}")


def _checked(x):
    """JSON values whose text says all about them. A key that is a number would become the same text as a string, and NaN is no JSON."""
    if isinstance(x, dict):
        for k, v in x.items():
            if type(k) is not str:
                raise TypeError(f"the key {k!r} is not a string")
            _checked(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _checked(v)
    elif type(x) is float and not math.isfinite(x) or not (x is None or type(x) in (str, int, float, bool)):
        raise TypeError(f"{x!r} is no JSON value")
    return x


def canonical(x):
    """The one way to write JSON values. A tuple is a list."""
    return json.dumps(_checked(x), sort_keys=True, separators=(",", ":"))


def key_of(kind, key_obj):
    if not KIND.fullmatch(kind):
        raise ValueError(f"{kind!r} cannot be the name of a directory")
    return hashlib.sha256(f"{SCHEMA}\0{kind}\0{canonical(key_obj)}".encode()).hexdigest()


class ArtifactCache:
    def __init__(self, root=None, key=None):
        self.root = (Path(root) if root is not None else config.cache_root()) / "artifacts"
        self.secret = key if key is not None else config.hmac_key()
        self.counts = dict.fromkeys(CacheStats.__dataclass_fields__, 0)

    def path(self, kind, key):
        return self.root / kind / key[:4] / f"{key}.json"

    def _mac(self, body):
        return hmac.new(self.secret, f"{SCHEMA}\0{body}".encode(), hashlib.sha256).hexdigest()

    def get(self, kind, key_obj):
        """What was put there for the same `key_obj`, or None. Tuples come back as lists."""
        key = key_of(kind, key_obj)
        if not config.enabled():
            return None
        try:
            data = self.path(kind, key).read_bytes()
        except FileNotFoundError:
            self.counts["misses"] += 1
            return None
        except OSError:
            self.counts["misses"] += 1
            self.counts["errors"] += 1
            return None
        try:
            entry = json.loads(data)
            body, mac = entry["body"], entry["mac"]
            if not hmac.compare_digest(mac.encode(), self._mac(body).encode()):
                raise ValueError("it was changed after it was written")
            said = json.loads(body)
            if [said["kind"], said["key"], said["question"]] != [kind, key, canonical(key_obj)]:
                raise ValueError("it is about something else")
            value = said["value"]
        except (ValueError, TypeError, KeyError, AttributeError, RecursionError) as e:
            self.counts["misses"] += 1
            self.counts["rejected"] += 1
            print(f"artifact cache: {kind} {key[:12]} is ignored: {e}", file=sys.stderr)
            return None
        self.counts["hits"] += 1
        return value

    def put(self, kind, key_obj, value):
        """Keeps a value, which must not be None, and returns its key."""
        if value is None:
            raise TypeError("None means that there is nothing")
        key = key_of(kind, key_obj)
        if config.enabled():
            body = canonical({"kind": kind, "key": key, "question": canonical(key_obj), "value": value})
            try:
                write_atomic(self.path(kind, key), json.dumps({"mac": self._mac(body), "body": body}).encode())
                self.counts["stored"] += 1
            except OSError as e:
                self.counts["errors"] += 1
                print(f"artifact cache: {kind} {key[:12]} is not kept: {e}", file=sys.stderr)
        return key

    def stats(self):
        return CacheStats(**self.counts)


# -- the one that all share ------------------------------------------------------------------------

@functools.lru_cache(8)
def _opened(root, key):
    return ArtifactCache(root, key)


def default_artifact_cache():
    """The cache in config.cache_root(). There is always one, but it neither says nor keeps anything while config.enabled() is false."""
    return _opened(config.cache_root(), config.hmac_key())


@functools.lru_cache(None)
def _complain(what):
    print(f"artifact cache: not used: {what}", file=sys.stderr)


def get(kind, key_obj):
    key_of(kind, key_obj)  # a question that cannot be asked is a mistake of the caller, whether there is a cache or not
    try:
        return default_artifact_cache().get(kind, key_obj) if config.enabled() else None
    except OSError as e:  # no usable key
        return _complain(str(e))


def put(kind, key_obj, value):
    key = key_of(kind, key_obj)
    try:
        return default_artifact_cache().put(kind, key_obj, value) if config.enabled() else key
    except OSError as e:
        _complain(str(e))
        return key


def stats():
    try:
        return default_artifact_cache().stats() if config.enabled() else CacheStats()
    except OSError:
        return CacheStats()

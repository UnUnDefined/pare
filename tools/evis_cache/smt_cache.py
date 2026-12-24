"""What Bitwuzla and Z3 said about an SMT-LIB2 text, kept for all worktrees of this user.

    from evis_cache import config, smt_cache
    fp = config.solver_fingerprint({"logic": "QF_AUFBV"})
    known = smt_cache.get_many(texts, "dual", fp)                    # {index: ("unsat", "unsat")}, only where both solvers said the same
    smt_cache.put_many([(text, "unsat", "unsat", 12, 40)], "dual", fp)

An entry is found by the text itself, never by the code that wrote it, so no edit of a prover can make it wrong or lose it: another question is
another text. What has to be believed is that the solvers were right when they were asked, and that nobody else has the key.

  kept       ("unsat", "unsat") and ("sat", "sat"). Never "unknown", a timeout, an error, or two answers that differ
  mode       how the solvers were asked, in a word of the caller. With `solver_fp` (config.solver_fingerprint) it is part of the key
  read       the HMAC over all fields has to fit, then length, SHA-256 and BLAKE2b, and the stored text has to be the same byte for byte. Whatever fails
             counts as `rejected` and as not there, and the next `put` replaces it
  conflict   if the same question ever gets the opposite answer, both are thrown away and it is said on stderr. One of them was a fault

SQLite (smt_v1.sqlite3, WAL) holds the entries, and texts of more than 16 KiB lie next to it in blobs/, one file each, put there by a rename.
Nothing in here raises because of a damaged or locked file: it counts as `errors`, and the solvers are asked.
"""
import functools
import hashlib
import hmac
import json
import math
import os
import random
import sqlite3
import sys
import tempfile
import threading
import time
import weakref
import zlib
from pathlib import Path

from . import config
from .canon_smt2 import NotCanonical, canonical_smt2
from .types import CacheStats, SmtCacheHit

SCHEMA = "evis-smt-v1"
FILE = "smt_v1.sqlite3"
INLINE = 16 * 1024  # bytes of a text that go into the database. Larger ones get a file
KEEP = frozenset({("unsat", "unsat"), ("sat", "sat")})
WAIT_MS = 60000
AT_ONCE = 500  # keys in one SELECT
COLUMNS = "key, smt_len, smt_sha, smt_b2b, words, bz_res, z3_res, bz_ms, z3_ms, note, created, mac"


def write_atomic(path, data):
    """All of it or nothing, whoever else writes or reads the same file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, mine = tempfile.mkstemp(prefix=".tmp-", dir=path.parent)
    try:
        with open(fd, "wb") as f:
            f.write(data)
        os.replace(mine, path)
    except BaseException:
        Path(mine).unlink(missing_ok=True)
        raise


_live = weakref.WeakSet()
os.register_at_fork(before=lambda: [c.close() for c in list(_live)])  # SQLite says that no connection may be carried into a child


class _Question:
    """A text in its canonical form, and the key it has under a mode and a pair of solvers."""
    __slots__ = ("words", "sha", "b2b", "key")

    def __init__(self, text, mode, solver_fp):
        self.words = canonical_smt2(text)
        self.sha, self.b2b = hashlib.sha256(self.words).hexdigest(), hashlib.blake2b(self.words, digest_size=32).hexdigest()
        self.key = hashlib.sha256(json.dumps([SCHEMA, mode, solver_fp, len(self.words), self.sha, self.b2b]).encode()).hexdigest()


class SmtCache:
    def __init__(self, root=None, key=None):
        self.root = Path(root) if root is not None else config.cache_root()
        self.secret = key if key is not None else config.hmac_key()
        self.links, self.bad, self.told = {}, set(), False
        self.counts = dict.fromkeys(CacheStats.__dataclass_fields__, 0)
        _live.add(self)

    def close(self):
        """Closes the connection of this thread. The next question opens another one."""
        db = self.links.pop((os.getpid(), threading.get_ident()), None)
        if db is not None:
            db.close()

    # -- the file
    def _link(self):
        """A connection of this thread in this process. One that was open before a fork must not be used after it."""
        me = os.getpid(), threading.get_ident()
        if me not in self.links:
            self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
            until = time.monotonic() + WAIT_MS / 1000
            while me not in self.links:
                try:
                    self.links[me] = self._new_link()
                except sqlite3.OperationalError as e:  # the change to WAL does not wait for others who do the same just now, whatever the timeout says
                    if "locked" not in str(e) or time.monotonic() > until:
                        raise
                    time.sleep(random.uniform(0.001, 0.02))
        return self.links[me]

    def _new_link(self):
        db = sqlite3.connect(self.root / FILE, timeout=WAIT_MS / 1000, isolation_level=None)
        try:
            db.execute(f"PRAGMA busy_timeout={WAIT_MS}")
            if db.execute("PRAGMA journal_mode").fetchone() != ("wal",):
                db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=NORMAL")
            db.execute("""CREATE TABLE IF NOT EXISTS smt (key TEXT PRIMARY KEY, smt_len INTEGER, smt_sha TEXT, smt_b2b TEXT, words BLOB, bz_res TEXT, z3_res TEXT,
                          bz_ms REAL, z3_ms REAL, note TEXT, created INTEGER, mac TEXT)""")
        except BaseException:
            db.close()
            raise
        return db

    def _failed(self, e):
        self.counts["errors"] += 1
        if not self.told:
            self.told = True
            print(f"smt cache: {self.root / FILE} is not used for now: {e}", file=sys.stderr)

    def _blob(self, sha):
        return self.root / "blobs" / sha[:4] / f"{sha}.smt2.z"

    # -- what makes an entry good
    def _mac(self, fields):
        return hmac.new(self.secret, json.dumps([SCHEMA, *fields]).encode(), hashlib.sha256).hexdigest()

    def _verified(self, q, row):
        """The hit that this row is for this question. ValueError if there is anything wrong with it."""
        key, size, sha, b2b, packed, bz, z3_, bz_ms, z3_ms, note, created, mac = row
        if not isinstance(mac, str) or not hmac.compare_digest(mac.encode(), self._mac([key, size, sha, b2b, bz, z3_, bz_ms, z3_ms, note, created]).encode()):
            raise ValueError("it was changed after it was written")
        if key != q.key or size != len(q.words) or sha != q.sha or b2b != q.b2b or (bz, z3_) not in KEEP:
            raise ValueError("it is about something else")
        if packed is None:
            packed = self._blob(sha).read_bytes()
        opened = zlib.decompressobj()
        if opened.decompress(packed, len(q.words) + 1) != q.words or not opened.eof:
            raise ValueError("its text is another one")
        return SmtCacheHit(key, bz, z3_, bz_ms, z3_ms, json.loads(note))

    def _rows(self, keys):
        for i in range(0, len(keys), AT_ONCE):
            some = keys[i:i + AT_ONCE]
            yield from self._link().execute(f"SELECT {COLUMNS} FROM smt WHERE key IN ({','.join('?' * len(some))})", some)

    def _known(self, questions):
        """{key: hit} for those of these questions that have a good entry."""
        by_key, out = {q.key: q for q in questions}, {}
        try:
            for row in self._rows(list(by_key)):
                try:
                    out[row[0]] = self._verified(by_key[row[0]], row)
                except (ValueError, TypeError, OSError, zlib.error):
                    self.counts["rejected"] += 1
                    self.bad.add(row[0])
        except (sqlite3.Error, OSError) as e:
            self._failed(e)
        return out

    # -- for everybody
    def lookup_many(self, queries, mode, solver_fp):
        """{index: SmtCacheHit}."""
        if not config.enabled():
            return {}
        asked = {}
        for i, text in enumerate(queries):
            try:
                asked[i] = _Question(text, mode, solver_fp)
            except NotCanonical:
                pass
        known = self._known(asked.values())
        out = {i: known[q.key] for i, q in asked.items() if q.key in known}
        self.counts["hits"] += len(out)
        self.counts["misses"] += len(queries) - len(out)
        return out

    def get_many(self, queries, mode, solver_fp):
        """{index: (answer of Bitwuzla, answer of Z3)}. What is not in there has to be asked."""
        return {i: (h.bz_res, h.z3_res) for i, h in self.lookup_many(queries, mode, solver_fp).items()}

    def put_many(self, entries, mode, solver_fp):
        """`entries`: (text, answer of Bitwuzla, answer of Z3, what it cost each of them in ms), and if the caller likes, a sixth: JSON values that come
        back as `SmtCacheHit.note`. What must not be kept is left out here."""
        if not config.enabled():
            return
        rows = {}
        for text, bz, z3_, bz_ms, z3_ms, *note in entries:
            try:
                bz_ms, z3_ms = float(bz_ms), float(z3_ms)
                if (bz, z3_) not in KEEP or not all(math.isfinite(x) and x >= 0 for x in (bz_ms, z3_ms)):
                    raise NotCanonical("no definite answer")
                q = _Question(text, mode, solver_fp)
            except NotCanonical:
                self.counts["refused"] += 1
                continue
            if q.key in rows:
                if rows[q.key] is not None and rows[q.key][1][5] != bz:  # the same question twice, with two answers
                    self._conflict(q)
                    rows[q.key] = None
            else:
                fields = [q.key, len(q.words), q.sha, q.b2b, bz, z3_, bz_ms, z3_ms, json.dumps(note[0] if note else None), int(time.time())]
                packed = zlib.compress(q.words, 1)
                rows[q.key] = q, (*fields[:4], packed, *fields[4:], self._mac(fields))
        try:
            self._store([r for r in rows.values() if r is not None])
        except (sqlite3.Error, OSError) as e:
            self._failed(e)

    def _store(self, rows):
        if not rows:
            return
        small = []
        for q, row in rows:
            if len(q.words) > INLINE:  # the file first: a row without it would be rejected
                write_atomic(self._blob(q.sha), row[4])
                row = (*row[:4], None, *row[5:])
            small.append((q, row))
        db, met = self._link(), []
        db.execute("BEGIN IMMEDIATE")
        try:
            for q, row in small:
                new = db.execute(f"INSERT OR {'REPLACE' if q.key in self.bad else 'IGNORE'} INTO smt ({COLUMNS}) VALUES ({','.join('?' * len(row))})", row).rowcount > 0
                self.counts["stored"] += new
                self.bad.discard(q.key)
                if not new:  # somebody else was faster
                    met.append((q, row[5]))
            db.execute("COMMIT")
        except BaseException:
            if db.in_transaction:
                db.execute("ROLLBACK")
            raise
        known = self._known([q for q, _ in met])
        for q, bz in met:
            if q.key in known and known[q.key].bz_res != bz:
                self._conflict(q)

    def _conflict(self, q):
        self.counts["conflicts"] += 1
        print(f"smt cache: question {q.key[:16]} got two different answers. It is not kept, and one of the runs was wrong", file=sys.stderr)
        self._link().execute("DELETE FROM smt WHERE key = ?", (q.key,))

    def stats(self):
        return CacheStats(**self.counts)


# -- the one that all share ------------------------------------------------------------------------

@functools.lru_cache(8)
def _opened(root, key):
    return SmtCache(root, key)


def default_smt_cache():
    """The cache in config.cache_root(). There is always one, but it neither says nor keeps anything while config.enabled() is false."""
    return _opened(config.cache_root(), config.hmac_key())


def _quietly(what, otherwise):
    """A cache that has no usable key or no place to be is no cache. It must not end a proof."""
    try:
        return what() if config.enabled() else otherwise
    except OSError as e:
        _complain(str(e))
        return otherwise


@functools.lru_cache(None)
def _complain(what):
    print(f"smt cache: not used: {what}", file=sys.stderr)


def lookup_many(queries, mode, solver_fp):
    return _quietly(lambda: default_smt_cache().lookup_many(queries, mode, solver_fp), {})


def get_many(queries, mode, solver_fp):
    return _quietly(lambda: default_smt_cache().get_many(queries, mode, solver_fp), {})


def put_many(entries, mode, solver_fp):
    return _quietly(lambda: default_smt_cache().put_many(entries, mode, solver_fp), None)


def stats():
    return _quietly(lambda: default_smt_cache().stats(), CacheStats())

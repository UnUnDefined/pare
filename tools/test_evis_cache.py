#!/usr/bin/env python3
"""Tests of the caches that all worktrees share (evis_cache), and of the places where pare_contract uses them.

    python3 -B tools/test_evis_cache.py [-v] [name of a test]        about 20 s, at most 8 small processes at once

Nothing here touches the real cache or the real key: every test has a directory of its own. Every way to damage or forge an entry has to end in a miss, and none
in an answer.
"""
import ctypes
import hashlib
import json
import multiprocessing
import os
import random
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
import zlib
from pathlib import Path
from unittest import mock

ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # no core dumps
TOOLS = Path(__file__).resolve().parent
sys.path[:0] = [str(TOOLS)]
from evis_cache import artifact_cache, canon_smt2, config, smt_cache  # noqa: E402
from evis_cache.canon_smt2 import NotCanonical, canonical_smt2  # noqa: E402
from evis_cache.types import CacheStats, SmtCacheHit  # noqa: E402
from pare_contract import proof_cache, solvers, verify  # noqa: E402

WORK = TOOLS.parent / "target/evis-cache-tests"
UNSAT, SAT = ("unsat", "unsat"), ("sat", "sat")
VARIABLES = ("EVIS_PROOF_CACHE", "EVIS_NO_PROOF_CACHE", "EVIS_CACHE_KEY", "PARE_CONTRACT_CACHE", "PARE_CONTRACT_CACHE_KEY")


def question(i, size=0):
    """An SMT-LIB2 text of at least so many bytes."""
    more = "".join(f"(define-fun f{j} () (_ BitVec 32) (bvadd x (_ bv{j} 32)))\n" for j in range(size // 50))
    return f"(set-logic QF_BV)\n(declare-const x (_ BitVec 32))\n{more}(assert (= x (_ bv{i} 32)))\n(check-sat)\n"


class Case(unittest.TestCase):
    def setUp(self):
        WORK.mkdir(parents=True, exist_ok=True)
        self.dir = Path(tempfile.mkdtemp(dir=WORK))
        self.addCleanup(shutil.rmtree, self.dir)
        clean = {k: v for k, v in os.environ.items() if k not in VARIABLES}
        patch = mock.patch.dict(os.environ, clean | {"EVIS_PROOF_CACHE": str(self.dir / "cache"), "EVIS_CACHE_KEY": str(self.dir / "key/cache.key")}, clear=True)
        patch.start()
        self.addCleanup(patch.stop)
        self.fp = config.solver_fingerprint()

    def smt(self):
        """A new object: everything is read from disk."""
        return smt_cache.SmtCache()

    def sql(self, *what):
        db = sqlite3.connect(self.dir / "cache" / smt_cache.FILE)
        try:
            with db:
                return db.execute(*what).fetchall()
        finally:
            db.close()


class Config(Case):
    def test_on_and_off(self):
        self.assertTrue(config.enabled())
        self.assertEqual(config.cache_root(), self.dir / "cache")
        for value in ("0", "off", "OFF", "none", ""):
            with mock.patch.dict(os.environ, {"EVIS_PROOF_CACHE": value}):
                self.assertFalse(config.enabled(), value)
        with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1"}):
            self.assertFalse(config.enabled())
        del os.environ["EVIS_PROOF_CACHE"]
        self.assertTrue(config.enabled())
        self.assertEqual(config.cache_root(), Path.home() / ".cache/evis-proof-cache")

    def test_which_key_file(self):
        self.assertEqual(config.key_file(), self.dir / "key/cache.key")
        with mock.patch.dict(os.environ, {"PARE_CONTRACT_CACHE_KEY": "/somewhere"}):
            self.assertEqual(config.key_file(), self.dir / "key/cache.key")
            del os.environ["EVIS_CACHE_KEY"]
            self.assertEqual(config.key_file(), Path("/somewhere"))
            del os.environ["PARE_CONTRACT_CACHE_KEY"]
            self.assertEqual(config.key_file(), Path.home() / ".config/evis/cache.key")

    def test_the_key_is_private_and_stays(self):
        key, f = config.hmac_key(), config.key_file()
        self.assertEqual((len(key), f.stat().st_mode & 0o777), (32, 0o600))
        self.assertEqual(config.hmac_key(), key)
        self.assertEqual([x.name for x in f.parent.iterdir()], [f.name])  # nothing is left over
        f.chmod(0o640)
        self.assertRaises(config.CacheKeyError, config.hmac_key)
        f.chmod(0o600)
        f.write_bytes(key[:31])
        self.assertRaises(config.CacheKeyError, config.hmac_key)
        f.write_bytes(b"")
        self.assertRaises(config.CacheKeyError, config.hmac_key)
        smt_cache.put_many([(question(1), *UNSAT, 1, 1)], "dual", self.fp)  # without a key there is no cache, and nobody is stopped by that
        self.assertEqual((smt_cache.get_many([question(1)], "dual", self.fp), smt_cache.stats()), ({}, CacheStats()))
        self.assertIsNone(artifact_cache.get("kind", "x"))
        self.assertEqual(len(artifact_cache.put("kind", "x", 1)), 64)

    def test_all_who_start_at_once_get_the_same_key(self):
        with multiprocessing.get_context("fork").Pool(8) as pool:
            self.assertEqual(len(set(pool.map(key_when, [time.time() + 0.2] * 8, chunksize=1))), 1)

    def test_the_fingerprint(self):
        import bitwuzla
        import z3
        said = json.loads(self.fp)
        self.assertEqual(said["z3"], z3.get_full_version())
        self.assertIn(bitwuzla.version(), said["bitwuzla"])
        self.assertEqual(said["gate"], proof_cache.GATE_VERSION)
        one, two = config.solver_fingerprint({"a": 1, "b": 2}), config.solver_fingerprint({"b": 2, "a": 1})
        self.assertEqual(one, two)
        self.assertEqual(len({one, self.fp, config.solver_fingerprint({"a": 1, "b": 3}), config.solver_fingerprint({"a": 1})}), 4)
        self.assertRaises(ValueError, config.solver_fingerprint, {"a": float("nan")})


def key_when(at):
    time.sleep(max(0, at - time.time()))
    return config.hmac_key()


class Canonical(unittest.TestCase):
    def test_comments_and_blanks_do_not_count(self):
        plain = "(set-logic QF_BV)(declare-const |a ; b| (_ BitVec 8)) (assert (= |a ; b| #x01))"
        same = ["  (set-logic\tQF_BV ) ; a comment (assert false)\n(declare-const |a ; b| (_ BitVec   8))\r\n\n (assert ( = |a ; b| #x01 ) )",
                '(set-logic QF_BV); "|\n(declare-const |a ; b| ;;; |\n (_ BitVec 8)) (assert (= |a ; b| #x01)) ; the end']
        self.assertEqual(canonical_smt2("(a ( b  c ) )\n"), b"(a (b c))")
        self.assertEqual(canonical_smt2(plain), b"(set-logic QF_BV)(declare-const |a ; b| (_ BitVec 8)) (assert (= |a ; b| #x01))")
        self.assertEqual({canonical_smt2(s).replace(b") (", b")(") for s in same}, {canonical_smt2(plain).replace(b") (", b")(")})
        self.assertEqual(canonical_smt2(""), b"")
        self.assertEqual(canonical_smt2(" ; only this"), b"")

    def test_quotes_stay_as_they_are(self):
        for text in ('(echo "a  ; b\n c")', '(echo "say ""  ( x )"" ")', "(assert |x  ( y ) ;\t|)", '(echo "|" "|  |")', "(f |\"| |  \"|)"):
            self.assertEqual(canonical_smt2(text), text.encode(), text)

    def test_what_differs_stays_different(self):
        texts = ["(a b)", "(ab)", "(a|b|)", "(a |b|)", "(a |b |)", "(a |B|)", '(a "b")', '(a "b" "c")', '(a "b""c")', "(a (b))", "(a)(b)", "(a b) c", "((a b))", "(assert #b0)", "(assert #b1)",
                 "(a |;b|)", "(a |x|y)", "(a |x| y)"]
        self.assertEqual(len({canonical_smt2(t) for t in texts}), len(texts))

    def test_doubtful_texts_are_turned_down(self):
        for text in ("(a |b)", '(a "b)', "(a) ; x\r(assert false)\n", "(a)\0(b)", "(a\x0bb)", "(a\x0cb)", "(a \x1c b)", "(a) ; \u2028(assert false)", "\ud800"):
            with self.assertRaises(NotCanonical, msg=repr(text)):
                canonical_smt2(text)
        canonical_smt2("(a) ; x\r\n(b)")  # an ordinary line break

    def test_random_layouts(self):
        """A text is taken apart and put together again with other blanks and comments. The result is the same, once more is the same again, and one change of a token is not."""
        rng = random.Random(4)
        tokens = ["(", ")", "assert", "x", "#b1", "(_ bv3 32)", "|q ; ( |", '"s  ;"', "bvadd", "t12"]
        blank = lambda: rng.choice([" ", "\n", "\t ", " ; c \"\n", "\r\n", "  ;;\n ;|\n"])  # noqa: E731
        for _ in range(2000):
            some = [rng.choice(tokens) for _ in range(rng.randrange(1, 14))]
            one, two = (canonical_smt2(blank() + "".join(t + blank() for t in some)) for _ in range(2))
            self.assertEqual(one, two)
            self.assertEqual(canonical_smt2(one.decode()), one)
            i = rng.randrange(len(some))
            other = [*some[:i], rng.choice([t for t in tokens if t != some[i]]), *some[i + 1:]]
            self.assertNotEqual(canonical_smt2(" ".join(other)), one)

    def test_real_questions_keep_their_meaning(self):
        b = verify._new_builder()
        x, y = b.sym("x; y", 16), b.sym("|z", 16)
        for goal, want in ((b.eq(b.add(x, y), b.add(y, x)), None), (b.ult(x, y), "sat"), (b.and_(b.ult(x, y), b.ult(y, x)), "unsat")):
            if goal.op != "const":
                text = solvers.smtlib([goal], True)
                short = canonical_smt2(text).decode() + "\n"
                self.assertLess(len(short), len(text))
                self.assertEqual({solvers._run_z3(t, 5000) for t in (text, short)} | {solvers._run_bitwuzla(text, 5000)}, {want})


def hammer(job):
    """One of 8 processes that all ask and answer the same questions. Returns what it saw that was wrong."""
    root, me, rounds, at = job
    c, fp, wrong = smt_cache.SmtCache(root), "solvers", []
    a = artifact_cache.ArtifactCache(root)
    time.sleep(max(0, at - time.time()))
    order = list(range(40))
    random.Random(me).shuffle(order)
    for _ in range(rounds):
        for i in order:
            text, want = question(i, 20000 if i % 8 == 0 else 0), UNSAT if i % 2 else SAT
            got = c.get_many([text], "dual", fp)
            if got not in ({}, {0: want}):
                wrong.append((i, got))
            if not got:
                c.put_many([(text, *want, me, i)], "dual", fp)
            if c.get_many([text], "dual", fp) != {0: want}:
                wrong.append((i, "is not there after it was written"))
            value = a.get("hammer", ["k", i])
            if value not in (None, {"i": i, "long": "x" * 5000}):
                wrong.append((i, value))
            a.put("hammer", ["k", i], {"i": i, "long": "x" * 5000})
    return wrong, c.stats(), a.stats()


class Smt(Case):
    def put(self, *entries, mode="dual", fp=None):
        c = self.smt()
        c.put_many(entries, mode, fp or self.fp)
        return c

    def test_hit_and_miss(self):
        texts = [question(i, size) for i, size in enumerate((0, 100, 40000))]
        c = self.smt()
        self.assertEqual(c.get_many(texts, "dual", self.fp), {})
        c.put_many([(texts[0], *UNSAT, 3, 4), (texts[2], *SAT, 5, 6.5, {"values": [1, 2]})], "dual", self.fp)
        for again in (c, self.smt()):
            self.assertEqual(again.get_many([*texts, texts[0]], "dual", self.fp), {0: UNSAT, 2: SAT, 3: UNSAT})
        hits = c.lookup_many(texts, "dual", self.fp)
        self.assertEqual([(h.bz_ms, h.z3_ms, h.ms, h.note) for h in hits.values()], [(3, 4, 7, None), (5, 6.5, 11.5, {"values": [1, 2]})])
        self.assertIsInstance(hits[0], SmtCacheHit)
        with self.assertRaises(AttributeError):
            hits[0].bz_res = "sat"
        s = c.stats()
        self.assertEqual((s.hits, s.misses, s.stored, s.rejected, s.errors), (5, 5, 2, 0, 0))
        self.assertEqual(c.get_many([texts[0].replace("\n", " ;x\n ")], "dual", self.fp), {0: UNSAT})  # another layout
        self.assertEqual(c.get_many([texts[0].replace("bv0", "bv1")], "dual", self.fp), {})
        self.assertEqual(len(list((self.dir / "cache/blobs").rglob("*.smt2.z"))), 1)  # only the large one has a file
        many = [question(1000 + i) for i in range(1203)]  # more than fit into one SELECT
        c.put_many([(t, *UNSAT, 1, 1) for t in many], "dual", self.fp)
        self.assertEqual(len(c.get_many(many, "dual", self.fp)), len(many))

    def test_the_whole_key_counts(self):
        c = self.put((question(1), *UNSAT, 1, 1))
        self.assertEqual(c.get_many([question(1)], "z3 alone", self.fp), {})
        for name in ("z3", "bitwuzla", "gate"):  # another version of a solver, or of what counts as proved
            changed = {**config._solvers(), name: "another"}
            with mock.patch.object(config, "_solvers", lambda: changed):
                self.assertNotEqual(config.solver_fingerprint(), self.fp)
                self.assertEqual(self.smt().get_many([question(1)], "dual", config.solver_fingerprint()), {}, name)
        self.assertEqual(c.get_many([question(1)], "dual", config.solver_fingerprint({"option": 1})), {})
        self.assertEqual(self.smt().get_many([question(1)], "dual", self.fp), {0: UNSAT})

    def test_only_definite_agreements_are_kept(self):
        answers = ("unsat", "sat", "unknown", "timeout", "error", "", None)
        some = [(question(100 * i + j), a, b, 1, 1) for i, a in enumerate(answers) for j, b in enumerate(answers)]
        c = self.put(*some)
        self.assertEqual(set(c.get_many([t for t, *_ in some], "dual", self.fp).values()), {UNSAT, SAT})
        self.assertEqual(self.sql("SELECT count(*) FROM smt"), [(2,)])
        self.assertEqual((c.stats().stored, c.stats().refused), (2, len(some) - 2))
        c.put_many([(question(7), *UNSAT, float("nan"), 1), (question(8), *UNSAT, -1, 1), ("(a |b", *UNSAT, 1, 1), ("(a)\0", *UNSAT, 1, 1)], "dual", self.fp)
        self.assertEqual(self.sql("SELECT count(*) FROM smt"), [(2,)])
        self.assertEqual(c.get_many(["(a |b", "(a)\0"], "dual", self.fp), {})

    def test_two_answers_to_one_question(self):
        """That can only be a fault, of a solver or of the machine. Nobody knows which one is right, so none is kept."""
        text = question(1)
        c = self.put((text, *SAT, 1, 1))
        with mock.patch("sys.stderr"):
            c.put_many([(text, *UNSAT, 1, 1)], "dual", self.fp)
            self.assertEqual((c.get_many([text], "dual", self.fp), c.stats().conflicts), ({}, 1))
            c.put_many([(question(2), *SAT, 1, 1), (question(2), *UNSAT, 1, 1), (question(2), *UNSAT, 1, 1)], "dual", self.fp)
        self.assertEqual((c.get_many([question(2)], "dual", self.fp), c.stats().conflicts), ({}, 2))
        c.put_many([(question(3), *SAT, 1, 1), (question(3), *SAT, 2, 2)], "dual", self.fp)
        self.assertEqual(c.get_many([question(3)], "dual", self.fp), {0: SAT})

    def test_nothing_forged_is_believed(self):
        text = question(1)
        for change in ("bz_res = 'unsat', z3_res = 'unsat'", "z3_res = 'unsat'", "mac = NULL", "mac = ''", "mac = x'00'", "mac = '\u00e9'", "mac = substr(mac, 2) || '0'", "bz_ms = 0", "bz_ms = 'much'", "note = '[60000]'",
                       "created = created + 1", "smt_len = smt_len + 1", "words = NULL", "words = x'00'", "words = 7", "words = substr(words, 1, length(words) - 4)"):
            c = self.put((text, *SAT, 5, 5))
            self.assertEqual(c.get_many([text], "dual", self.fp), {0: SAT}, change)
            self.sql(f"UPDATE smt SET {change}")
            c = self.smt()
            self.assertEqual((c.get_many([text], "dual", self.fp), c.stats().rejected, c.stats().hits), ({}, 1, 0), change)
            c.put_many([(text, *SAT, 5, 5)], "dual", self.fp)  # the good answer takes its place
            self.assertEqual(self.smt().get_many([text], "dual", self.fp), {0: SAT}, change)

    def test_a_checksum_without_the_key_is_not_enough(self):
        text = question(1)
        self.put((text, *SAT, 5, 5))
        row = dict(zip(smt_cache.COLUMNS.split(", "), self.sql(f"SELECT {smt_cache.COLUMNS} FROM smt")[0]))
        fields = [row[k] for k in ("key", "smt_len", "smt_sha", "smt_b2b")] + ["unsat", "unsat"] + [row[k] for k in ("bz_ms", "z3_ms", "note", "created")]
        said = json.dumps([smt_cache.SCHEMA, *fields]).encode()
        for mac in (hashlib.sha256(said).hexdigest(), smt_cache.hmac.new(b"", said, hashlib.sha256).hexdigest(), smt_cache.hmac.new(b"k" * 32, said, hashlib.sha256).hexdigest()):
            self.sql("UPDATE smt SET bz_res = 'unsat', z3_res = 'unsat', mac = ?", (mac,))
            c = self.smt()
            self.assertEqual((c.get_many([text], "dual", self.fp), c.stats().rejected), ({}, 1))
        config.key_file().write_bytes(b"x" * 32)  # and with another key, nothing old is believed
        self.sql("UPDATE smt SET bz_res = 'sat', z3_res = 'sat', mac = ?", (row["mac"],))
        c = self.smt()
        self.assertEqual((c.get_many([text], "dual", self.fp), c.stats().rejected), ({}, 1))

    def test_an_entry_under_another_key(self):
        """The good entry of a question that is unsat, under the key of one that is sat."""
        for size in (0, 40000):
            yes, no = question(1, size), question(2, size)
            c = self.put((yes, *UNSAT, 1, 1), (no, *SAT, 1, 1))
            keys = [smt_cache._Question(t, "dual", self.fp).key for t in (yes, no)]
            self.sql("DELETE FROM smt WHERE key = ?", (keys[1],))
            self.sql("UPDATE smt SET key = ? WHERE key = ?", keys[::-1])
            c = self.smt()
            self.assertEqual((c.get_many([no], "dual", self.fp), c.stats().rejected), ({}, 1))
            self.sql("DELETE FROM smt")

    def test_damaged_files_of_large_texts(self):
        text, other = question(1, 40000), question(2, 40000)
        self.put((text, *UNSAT, 1, 1), (other, *UNSAT, 1, 1))
        mine, theirs = (self.smt()._blob(smt_cache._Question(t, "dual", self.fp).sha) for t in (text, other))
        good = mine.read_bytes()
        for bad in (b"", good[:-1], good[:100], good, theirs.read_bytes(), zlib.compress(b"x" * 10 ** 7), None):
            mine.unlink(missing_ok=True) if bad is None else mine.write_bytes(bad)
            c = self.smt()
            want = ({0: UNSAT}, 0) if bad == good else ({}, 1)
            self.assertEqual((c.get_many([text], "dual", self.fp), c.stats().rejected), want)
            c.put_many([(text, *UNSAT, 1, 1)], "dual", self.fp)
            self.assertEqual(self.smt().get_many([text], "dual", self.fp), {0: UNSAT})

    def test_a_database_that_cannot_be_used(self):
        root = self.dir / "cache"
        root.mkdir()
        (root / smt_cache.FILE).write_bytes(b"this is no database" * 1000)
        c = self.smt()
        with mock.patch("sys.stderr"):
            c.put_many([(question(1), *UNSAT, 1, 1)], "dual", self.fp)
            self.assertEqual(c.get_many([question(1)], "dual", self.fp), {})
        self.assertEqual((c.stats().errors, c.stats().hits), (2, 0))
        (root / smt_cache.FILE).unlink()
        self.assertEqual(self.put((question(1), *UNSAT, 1, 1)).get_many([question(1)], "dual", self.fp), {0: UNSAT})

    def test_turned_off(self):
        text = question(1)
        smt_cache.put_many([(text, *UNSAT, 1, 1)], "dual", self.fp)
        self.assertEqual(smt_cache.get_many([text], "dual", self.fp), {0: UNSAT})
        c, before = smt_cache.default_smt_cache(), smt_cache.stats()
        with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1"}):
            for x in (smt_cache, c):
                self.assertEqual(x.get_many([text], "dual", self.fp), {})
                x.put_many([(question(2), *UNSAT, 1, 1)], "dual", self.fp)
            artifact_cache.put("kind", 1, 1)
            self.assertIsNone(artifact_cache.get("kind", 1))
        self.assertEqual(smt_cache.stats(), before)
        self.assertEqual(self.sql("SELECT count(*) FROM smt"), [(1,)])
        self.assertFalse((self.dir / "cache/artifacts").exists())

    def test_eight_processes_and_the_same_questions(self):
        root, at = self.dir / "cache", time.time() + 0.5
        config.hmac_key()
        with multiprocessing.get_context("fork").Pool(8) as pool:
            got = pool.map(hammer, [(root, me, 4, at) for me in range(8)], chunksize=1)
        self.assertEqual([w for wrong, *_ in got for w in wrong], [])
        for _, smt, artifacts in got:
            self.assertEqual((smt.rejected, smt.errors, smt.conflicts, artifacts.rejected, artifacts.errors), (0, 0, 0, 0, 0))
        self.assertEqual(self.sql("SELECT count(*), count(DISTINCT key) FROM smt"), [(40, 40)])  # one row each, whoever was first
        self.assertEqual(sum(s.stored for _, s, _ in got), 40)
        self.assertEqual(len(list((root / "artifacts").rglob("*.json"))), 40)
        self.assertEqual(list(root.rglob(".tmp-*")), [])

    def test_a_connection_does_not_go_through_a_fork(self):
        c = self.put((question(1), *UNSAT, 1, 1))
        self.assertEqual(len(c.links), 1)
        child = os.fork()
        if not child:
            os._exit(0 if not c.links and c.get_many([question(1)], "dual", self.fp) == {0: UNSAT} else 1)
        self.assertEqual(os.waitpid(child, 0)[1], 0)
        self.assertEqual(c.get_many([question(1)], "dual", self.fp), {0: UNSAT})


class Artifacts(Case):
    def test_what_is_put_comes_back(self):
        c = artifact_cache.ArtifactCache()
        self.assertIsNone(c.get("copy", ["part", 1]))
        for value in ({"ok": True, "ms": 1.5, "parts": [1, None, "\u00e9\u2028"]}, [], 0, False, "", {}):
            key = c.put("copy", ["part", 1], value)
            self.assertEqual(c.get("copy", ("part", 1)), value)
            self.assertTrue(c.path("copy", key).is_file())
        self.assertIsNone(c.get("other", ["part", 1]))
        self.assertIsNone(c.get("copy", ["part", 2]))
        self.assertIsNone(c.get("copy", ["part", "1"]))
        self.assertRaises(TypeError, c.put, "copy", 1, None)
        for bad in ({1: 2}, float("nan"), b"x", {"a": [{2: 3}]}, {1, 2}, Path("x")):  # their text would not say all about them
            self.assertRaises(TypeError, c.get, "copy", bad)
            self.assertRaises(TypeError, c.put, "copy", "k", bad)
        for kind in ("", "..", "a/b", ".hidden", "x" * 65, "a\n"):
            self.assertRaises(ValueError, c.put, kind, 1, 1)

    def test_nothing_forged_is_believed(self):
        c = artifact_cache.ArtifactCache()
        lie, truth = c.path("copy", c.put("copy", "lie", {"proved": False})), c.path("copy", c.put("copy", "truth", {"proved": True}))
        good = lie.read_bytes()
        entry = json.loads(good)
        body = entry["body"].replace("false", "true")
        self.assertNotEqual(body, entry["body"])
        for bad in (truth.read_bytes(), json.dumps({**entry, "body": body}).encode(), json.dumps({"mac": hashlib.sha256(body.encode()).hexdigest(), "body": body}).encode(),
                    good[:-5], good[:20], b"", b"[]", b"7", b"null", b'{"mac": 1, "body": 2}', b"\xff\xfe", b"[" * 100000):
            lie.write_bytes(bad)
            again = artifact_cache.ArtifactCache()
            with mock.patch("sys.stderr"):
                self.assertIsNone(again.get("copy", "lie"), bad[:60])
            self.assertEqual((again.stats().rejected, again.stats().hits), (1, 0))
        lie.write_bytes(good)
        self.assertEqual(c.get("copy", "lie"), {"proved": False})
        moved = c.path("other", artifact_cache.key_of("other", "truth"))  # as if it were of another kind
        moved.parent.mkdir(parents=True)
        shutil.copy(truth, moved)
        with mock.patch("sys.stderr"):
            self.assertIsNone(c.get("other", "truth"))
        config.key_file().write_bytes(b"x" * 32)
        with mock.patch("sys.stderr"):
            self.assertIsNone(artifact_cache.ArtifactCache().get("copy", "truth"))


# -- in pare_contract --------------------------------------------------------------------------------------------

def asked(what, limit=20000, prefix="", noise=0):
    """(answer, solver calls, counted ms, the example) for a question in a Builder of its own."""
    b = verify._new_builder()
    for i in range(noise):
        b.add(b.sym(f"noise{i}", 32), b.const(32, i))
    x, y = b.sym(prefix + "x", 32), b.sym(prefix + "y", 32)
    low, wide = lambda t: b.ult(t, b.const(32, 1 << 12)), b.apply("mul", 64, [b.zext(x, 64), b.zext(y, 64)])  # noqa: E731
    ts = {"unsat": [b.eq(b.ext(b.apply("mul", 32, [x, x]), 0, 2), b.const(2, 2)), low(y)],
          "sat": [b.eq(b.apply("mul", 32, [x, y]), b.const(32, 35)), low(x), low(y), b.ult(b.const(32, 1), x), b.ult(b.const(32, 1), y)],
          "hard": [b.eq(wide, b.const(64, 2 ** 61 - 1)), b.ult(b.const(32, 1), x), b.ult(b.const(32, 1), y)]}[what]  # a prime
    s, before = verify.session(b), solvers.CLOCK.ms
    r = s.refute(ts, True, limit)
    return r, s.calls, solvers.CLOCK.ms - before, s.example(ts, True) if r == "sat" else None


class Solvers(Case):
    def test_answers_are_found_again(self):
        cold = asked("unsat")
        self.assertEqual((cold[0], cold[1] > 0), ("unsat", True))
        self.assertEqual(asked("unsat", prefix="another ", noise=9)[:2], ("unsat", 0))  # names and what was built before do not matter
        self.assertAlmostEqual(asked("unsat")[2], cold[2], places=6)  # it costs as much as it did, by the counted clock
        cold = asked("sat")
        r, calls, ms, example = asked("sat", prefix="other")
        self.assertEqual((r, calls), ("sat", 0))
        self.assertEqual({example["otherx"], example["othery"]}, {5, 7})  # the values come with it, under the names here
        self.assertAlmostEqual(ms, cold[2], places=6)
        text = "(set-logic QF_BV)\n(declare-const x (_ BitVec 8))\n(assert (bvult x (_ bv0 8)))\n(check-sat)\n"
        self.assertEqual(solvers.refute(text), "unsat")
        with mock.patch.object(solvers, "_OURS", ()), mock.patch.object(solvers, "_run_bitwuzla", side_effect=AssertionError):
            self.assertEqual(solvers.refute(text + "; a comment"), "unsat")

    def test_z3_confirms_a_hard_sat_with_the_values_of_bitwuzla(self):
        """The product of two primes: to find them takes a while, to see that they fit takes none. And values that do not fit are not confirmed."""
        b = verify._new_builder()
        x, y = b.sym("x", 24), b.sym("y", 24)
        ts = [b.eq(b.apply("mul", 48, [b.zext(x, 48), b.zext(y, 48)]), b.const(48, 1048573 * 1048571)), b.ult(b.const(24, 1), x), b.ult(b.const(24, 1), y)]
        s = verify.session(b)
        good = {"x": 1048573, "y": 1048571}
        self.assertEqual(s.ask(solvers.InZ3, ts, True, solvers.EASY_MS), "unknown")
        self.assertEqual(s.ask(solvers.InZ3, ts, True, solvers.EASY_MS, False, good), "sat")
        self.assertEqual(s.ask(solvers.InZ3, ts, True, solvers.EASY_MS, False, {"x": 1048573, "y": 1048572}), "unsat")
        if s.refute(ts, True, 20000) == "sat":  # and so it is kept
            self.assertEqual(self.sql("SELECT bz_res, z3_res FROM smt"), [SAT])

    def test_no_answer_is_not_an_answer(self):
        for _ in range(2):
            r, calls, *_ = asked("hard", 100)
            self.assertEqual((r, calls > 0), ("unknown", True))
        self.assertEqual(self.sql("SELECT count(*) FROM smt") if (self.dir / "cache" / smt_cache.FILE).exists() else [(0,)], [(0,)])

    def test_a_shorter_limit(self):
        """An answer that took longer than there is time now would not have been found, so it is not taken from the cache either."""
        asked("unsat")
        db = smt_cache.default_smt_cache()
        text = next(zlib.decompress(w).decode() for w, in self.sql("SELECT words FROM smt"))
        self.sql("DELETE FROM smt")
        db.put_many([(text, *UNSAT, 700, 300, [5000])], solvers.MODE, solvers._how())
        self.assertGreater(asked("unsat", 400)[1], 0)
        self.assertEqual(asked("unsat", 1000)[1], 0)
        self.assertEqual(asked("unsat", 5000)[1], 0)
        self.assertEqual(asked("unsat", 60000)[1], 0)

    def test_when_the_cache_is_not_asked(self):
        def live(why):
            with self.subTest(why):
                self.assertGreater(asked("unsat")[1], 0)
        asked("unsat")
        with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1"}):
            live("turned off")
        with mock.patch.object(verify, "STRICT_SMT", True):
            live("strict")
        refute = solvers.Session.refute
        with mock.patch.object(solvers.Session, "refute", lambda *a: refute(*a)):
            live("somebody listens")
        lower = solvers._lower
        with mock.patch.object(solvers, "_lower", lambda *a: lower(*a)):
            live("somebody changed how terms are handed over")
        check = solvers.InZ3.check
        with mock.patch.object(solvers.InZ3, "check", lambda *a, **k: check(*a, **k)):
            live("somebody changed a solver")
        self.assertEqual(asked("unsat")[1], 0)

    def test_a_solver_that_lies_leaves_nothing_behind(self):
        with mock.patch.object(solvers.InBitwuzla, "check", lambda self, *a, **k: "unsat"), mock.patch.object(solvers.InZ3, "check", lambda *a, **k: "unsat"), mock.patch.object(solvers.InBitwuzla, "few", None, create=True):
            self.assertEqual(asked("sat")[0], "unsat")
        self.assertEqual(asked("sat")[0], "sat")

    def test_a_forged_answer_is_not_a_proof(self):
        asked("sat")
        self.sql("UPDATE smt SET bz_res = 'unsat', z3_res = 'unsat'")
        r, calls, *_ = asked("sat")
        self.assertEqual((r, calls > 0), ("sat", True))

    def test_the_same_text_whatever_was_built_before(self):
        texts = set()
        for noise in (0, 1, 30):
            b = verify._new_builder()
            for i in range(noise):
                b.add(b.sym(f"noise{i}", 32), b.const(32, i))
            x = b.zext(b.sym(f"x{noise}", 8), 64)
            table = bytes(random.Random(1).randbytes(256))
            texts.add(canonical_smt2(solvers.smtlib([b.eq(b.lut(table, 1, x), b.const(8, table[7]))], True, True)))
        self.assertEqual(len(texts), 1)
        self.assertEqual(solvers._run_z3(texts.pop().decode() + "\n", 5000), "sat")


class Contracts(Case):
    def test_a_file_for_each_entry(self):
        c = proof_cache.ProofCache(self.dir / "proofs")
        for i in range(3):
            for value in ("first", "second"):
                c.put({"is": [value, i]}, "something", i)
        self.assertEqual([len((self.dir / "proofs" / c.key("something", i)).read_bytes().splitlines()) for i in range(3)], [1] * 3)
        self.assertEqual(len(list((self.dir / "proofs").iterdir())), 3)
        again = proof_cache.ProofCache(self.dir / "proofs")
        self.assertEqual([again.get("something", i) for i in range(4)], [{"is": ["second", i]} for i in range(3)] + [None])
        self.assertEqual((again.hits, again.misses, again.rejected), (3, 1, 0))

    def test_the_shared_directory(self):
        self.assertIsNone(proof_cache.current())  # never without being asked for
        with mock.patch.dict(os.environ, {"PARE_CONTRACT_CACHE": "shared"}):
            self.assertEqual(proof_cache.current().dir, self.dir / "cache/contracts")
            proof_cache.current().put({"is": 1}, "something")
            self.assertEqual(proof_cache.answer(lambda: self.fail("it is known"), "something"), 1)
            with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1"}):
                self.assertIsNone(proof_cache.shared())
                self.assertIsNone(proof_cache.current().get("something"))
                self.assertEqual(proof_cache.answer(lambda: 2, "something"), 2)
            self.assertEqual(proof_cache.answer(lambda: self.fail("it is known"), "something"), 1)

    def test_the_accelerator_and_the_scanner_count(self):
        """A copy of the tools, in which one byte of a file outside pare_contract is changed after the other. Every key has to change with it."""
        root = self.dir / "tree"
        for d in ("tools/pare_contract", "tools/pare_alive2", "tools/evis_cache", "tools/evis_accel", "src/scan"):
            shutil.copytree(TOOLS.parent / d, root / d, ignore=shutil.ignore_patterns("__pycache__"))
        (root / "src/bin").mkdir()
        shutil.copy(TOOLS.parent / "src/bin/pare-scan.rs", root / "src/bin")
        look = "import sys; sys.path.insert(0, sys.argv[1]); from pare_contract import proof_cache as p; print(p.code(('check_self',)), p.checker(), len(p.OUTSIDE))"
        def keys():
            return subprocess.run([sys.executable, "-B", "-c", look, str(root / "tools")], capture_output=True, text=True, check=True).stdout.split()
        before = keys()
        self.assertGreater(int(before[2]), 15)
        seen = {tuple(before[:2])}
        for f in ("tools/evis_accel/__init__.py", "tools/evis_accel/src/lib.rs", "tools/evis_cache/smt_cache.py", "src/scan/eval.rs", "src/bin/pare-scan.rs"):
            old = (root / f).read_bytes()
            (root / f).write_bytes(old + b"\n")
            now = keys()
            self.assertTrue(all(a != b for a, b in zip(before[:2], now)), f)
            seen.add(tuple(now[:2]))
            (root / f).write_bytes(old)
        self.assertEqual((keys(), len(seen)), (before, 6))
        (root / "target").mkdir()
        (root / "tools/evis_accel/bench.py").write_text("# only measures")
        self.assertEqual(keys(), before)


def tearDownModule():
    if WORK.exists() and not any(WORK.iterdir()):
        WORK.rmdir()


if __name__ == "__main__":
    unittest.main(verbosity=2 if "-v" in sys.argv else 1)

"""Exercise the Wave 3 manifest without modifying the tracked stores."""

import io
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path

import pare_wave3_rattle as wave
from merge_ood_certs import CERTS, merge, read

DELTA = CERTS / "wave3_certs_delta.json"
BASE = CERTS / "pare_certs.json"


class Wave3Test(unittest.TestCase):
    def test_manifest_and_merge(self):
        old = read(BASE)
        records = read(DELTA)
        self.assertEqual(len(records), 12)
        self.assertEqual(set(records), {f"{f}:{k}" for f, k, _ in wave.families()})
        self.assertTrue(records.keys().isdisjoint(old))
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            path = Path(tmp)
            merge(BASE, DELTA, path)
            merged = path / "pare_certs.json"
            self.assertEqual(read(merged), old | records)
            tsv = (path / "pare_certs.tsv").read_text()
            self.assertEqual(
                [row.split("\t")[0] for row in tsv.splitlines()], sorted(old | records)
            )
            merge(merged, DELTA, path)
            self.assertEqual(read(merged), old | records)
            self.assertEqual(tsv, (path / "pare_certs.tsv").read_text())

    def test_replay(self):
        records = read(DELTA)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(lambda row: wave.verify(root, *row), wave.families()))
            for family, kind, factory in wave.families():
                with self.subTest(kind=kind):
                    rebuilt = wave.harvest(root / kind, family, kind, factory)
                    self.assertEqual(rebuilt, records[f"{family}:{kind}"])


if __name__ == "__main__":
    unittest.main()

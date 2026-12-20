"""Check OOD delta integrity and the two intentionally superseded keys."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from merge_ood_certs import CERTS, UPGRADES, merge, read

BASE = CERTS / "pare_certs.json"
DELTA = CERTS / "ood_certs_delta.json"


class MergeTest(unittest.TestCase):
    def test_merge_twice(self):
        before = read(BASE)
        edits = read(DELTA)
        self.assertEqual(len(edits), 10)
        self.assertTrue(UPGRADES.keys() <= edits.keys())
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            out = Path(tmp)
            merge(BASE, DELTA, out)
            merged = out / "pare_certs.json"
            result = read(merged)
            self.assertEqual(result, before | edits)
            tsv = (out / "pare_certs.tsv").read_text()
            self.assertEqual(
                [r.split("\t")[0] for r in tsv.splitlines()], sorted(result)
            )
            merge(merged, DELTA, out)
            self.assertEqual(tsv, (out / "pare_certs.tsv").read_text())
            self.assertEqual(result, read(merged))

    def test_reject_bad_delta(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            for field, value in (
                ("bytes_hex", "00"),
                ("axioms", ["bad"]),
                ("bridge_sha256", ""),
                ("abi_sig", "wrong"),
            ):
                with self.subTest(field=field):
                    data = json.loads(DELTA.read_text())
                    cert = next(
                        c for c in data["certificates"] if c["cert_key"] in UPGRADES
                    )
                    cert[field] = value
                    path.write_text(json.dumps(data))
                    with self.assertRaises(ValueError):
                        merge(BASE, path, Path(tmp))
                    self.assertFalse((Path(tmp) / "pare_certs.json").exists())


if __name__ == "__main__":
    unittest.main()

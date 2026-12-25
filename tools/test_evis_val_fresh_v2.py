#!/usr/bin/env python3
"""Offline integrity checks for the plain Val-Fresh v2 freeze."""
import collections
import json
import re
import sys
import tomllib
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evis_bench import val_fresh as v1, val_fresh_v2 as v2  # noqa: E402

VF = v2.vf
MANIFEST = VF.read_manifest(v2.MANIFEST)
ROWS = MANIFEST["workloads"]
V1 = v1.read_manifest(v1.MANIFEST)
# Repository names from Dev-84's open sources/{train,val,val2} exports.
# Its three trees/*/needs.json files also name the Cargo packages.
DEV_CRATES = """adler2 aHash base32 bio-seq bmp bspline cgmath claxon configparser crcxx daachorse difflib
elf fst glam-rs hex hound http humantime image-gif itoa jpeg-decoder json-rust libbzip2-rs
libflate lz4_flex lzfse_rust metrohash microfft murmur3 nalgebra num-bigint pcx postcard pulldown-cmark punycode
qoi resp rkyv roxmltree rust-csv rust-url ruzstd seahash semver seq_io serde_json sha1_smol
sha2-const simple-dns simplecss siphasher texture2ddecoder tinyjson toml tsz unsigned-varint urlencoding uuid vbyte
wildmatch xml-rs xxhash-rust yazi""".split()
DEV_ALIASES = "ahash csv-core gif glam json libbz2-rs-sys percent-encoding serde url xml".split()
LIBRARIES = """sucds bitstream-io rax parry3d sprs Chipmunk2D microlp varisat bliss
glidesort vergesort fancy-regex strsim pcre2 kurbo fann rhai naga quickjs ml-kem
bls12_381 mbedtls fundsp lewton speexdsp etherparse mpack brotli""".split()


def identities(rows):
    # Include the published workload label and all credited libraries. A
    # different suffix or a change in Rust hyphenation must not hide a match.
    return {re.sub("[^a-z0-9]+", "_", s.lower())
            for name, w in rows.items() for s in (name, w.get("library", name), *w.get("own", ()))}


class Manifest(unittest.TestCase):
    def test_roster(self):
        ordered = sorted(ROWS.values(), key=lambda w: w["spec_row"])
        self.assertEqual([w["spec_row"] for w in ordered], list(range(1, 29)))
        self.assertEqual([w["library"] for w in ordered], LIBRARIES)
        self.assertEqual(collections.Counter(w["lang"] for w in ordered), {"rust": 17, "cpp": 2, "c": 9})
        domains = collections.Counter(w["domain"] for w in ordered)
        self.assertEqual(len(domains), 11)
        self.assertLessEqual(max(domains.values()), 3)
        self.assertEqual([w["domain"] for w in ordered],
                         [w["domain"] for w in sorted(V1["workloads"].values(), key=lambda w: w["spec_row"])])
        for name, w in ROWS.items():
            self.assertNotRegex(f"{name} {w['library']}".lower(), r"hash|crc|adler|sha\d|md[45]|blake|xxh|sip|murmur|fnv|checksum|digest")

    def test_no_overlap(self):
        # corpus_tiers is the public manifest of the three Dev-84 splits.
        for filename, count in (("corpus_tiers.json", 84), ("train_cc_manifest.json", 12), ("val_fresh_manifest.json", 28)):
            with self.subTest(filename):
                old = VF.read_manifest(v2.HERE / filename)["workloads"]
                self.assertEqual(len(old), count)
                known = identities(old)
                if filename == "corpus_tiers.json":
                    self.assertEqual(len(set(DEV_CRATES)), 64)
                    self.assertEqual(collections.Counter(r["split"] for r in old.values()), {"train": 25, "val": 28, "val2": 31})
                    known |= identities(dict.fromkeys(DEV_CRATES + DEV_ALIASES, {}))
                hits = {(a, b) for a in identities(ROWS) for b in known
                        if a == b or a.startswith(b + "_") or b.startswith(a + "_")}
                self.assertFalse(hits, hits)
                self.assertTrue({w["sha256"] for w in ROWS.values()}.isdisjoint(w.get("sha256") for w in old.values()))

    def test_schema_and_gates(self):
        self.assertEqual(MANIFEST.keys(), V1.keys())
        self.assertEqual(MANIFEST["schema"], "evis.val_fresh.v1")
        self.assertEqual(MANIFEST["base_flags"], V1["base_flags"])
        self.assertEqual(MANIFEST["toolchain"].keys(), V1["toolchain"].keys())
        self.assertEqual(MANIFEST["toolchain"]["rust"], "nightly-2026-08-15")
        self.assertRegex(MANIFEST["toolchain"]["clang"], r"clang version 23\.")
        self.assertEqual(MANIFEST["admission"], {"own_crate_ir_pct_min": 50, "alloc_ir_pct_max": 20, "plain_ms": [0.2, 15]})
        for name, w in ROWS.items():
            with self.subTest(name):
                self.assertRegex(name, r"^[a-z0-9]+(_[a-z0-9]+)+$")
                self.assertRegex(w["sha256"], r"^[a-f0-9]{64}$")
                self.assertRegex(w["expected_checksum"], r"^[a-f0-9]{16}$")
                self.assertGreater(w["plain_ir"], 0)
                self.assertEqual(VF.verdict(w), [])
                self.assertEqual(w["ir_by"]["own"], w["own_crate_ir_pct"])
                self.assertAlmostEqual(sum(w["ir_by"].values()), 100, delta=0.05)
        row = next(iter(ROWS.values()))
        for key, value in (("plain_ms", 0.199), ("plain_ms", 15.001), ("own_crate_ir_pct", 49.99), ("alloc_ir_pct", 20.01)):
            self.assertTrue(VF.verdict({**row, key: value}))

    def test_pins(self):
        self.assertEqual(MANIFEST["frozen"]["harness_sha256"], VF.harness_files())
        cargo, lock = [tomllib.loads((v2.SOURCES / "rust" / f).read_text()) for f in ("Cargo.toml", "Cargo.lock")]
        self.assertEqual(cargo["profile"]["release"]["opt-level"], 3)
        packages = {(p["name"], p["version"]): p.get("checksum") for p in lock["package"]}
        for name, w in ROWS.items():
            with self.subTest(name):
                if w["lang"] == "rust":
                    self.assertEqual(w["own"], [w["library"]])
                    pin = cargo["dependencies"][w["library"]]
                    self.assertEqual(pin if isinstance(pin, str) else pin["version"], "=" + w["version"])
                    self.assertEqual(packages[w["library"], w["version"]], w["sha256"])
                else:
                    self.assertTrue(w["url"].startswith("https://"))
                    self.assertIn(w["commit"] or w["version"], w["url"])
                    for src in w["harness"]:
                        self.assertTrue((v2.SOURCES / "cc" / src).is_file())
                    archive = v2.cache() / "downloads" / (w["name"] + ".tar.gz")
                    if archive.is_file():
                        self.assertEqual(VF.sha256(archive), w["sha256"])

    def test_plain_build_inputs(self):
        rust = ["-Copt-level=3", "-Ccodegen-units=1", "-Ctarget-cpu=native"]
        for name, row in ROWS.items():
            if row["lang"] == "rust":
                self.assertEqual(row["flags"], rust, name)
            else:
                self.assertTrue(all(x.startswith(("-D", "-std=")) or x == "-fwrapv" for x in row["flags"]), name)
        self.assertIn("-DBROTLI_BUILD_PORTABLE", ROWS["brotli_tiles"]["flags"])
        self.assertNotIn("-DSUPPORT_JIT", ROWS["pcre2_paths"]["flags"])
        self.assertIn('-DMBEDTLS_CONFIG_FILE="scalar_config.h"', ROWS["mbedtls_verify"]["flags"])
        for path in v2.SOURCES.rglob("*"):
            if path.suffix in {".rs", ".c", ".cpp", ".h"}:
                self.assertNotRegex(path.read_text().lower(), r"avx2|_mm256|__m256|mbedtls_have_asm|support_jit")

    def test_checksums(self):
        frozen = {n: w["expected_checksum"] for n, w in ROWS.items()}
        self.assertEqual(VF.digest(frozen), "fbec17095289d61c968c3e5994d130e9cce2cf0124b14578e483d787be43f19b")
        self.assertEqual(VF.FINAL["orders"], 24)
        # On the freezing host check all 672 observations. Other machines can
        # still verify the pinned results without downloading or running code.
        evidence = v2.cache() / f"layouts-{VF.digest(MANIFEST)}.json"
        if evidence.exists():
            self.assertEqual(json.loads(evidence.read_text()), {n: [x] * 24 for n, x in frozen.items()})


class Blindness(unittest.TestCase):
    def test_isolated_runner(self):
        self.assertNotEqual(VF.MANIFEST, v1.MANIFEST)
        self.assertNotEqual(VF.SOURCES, v1.SOURCES)
        self.assertEqual(VF.cache(), Path.home() / ".cache/evis-val-fresh-v2")
        self.assertNotEqual(VF.cache(), v1.cache())
        self.assertEqual(VF.looks(), [])
        self.assertEqual(v1.MS, (0.1, 20.0))
        self.assertEqual(VF.MS, (0.2, 15.0))
        self.assertEqual(VF.CC["wall"], ("-O3", "-march=native", "-ffunction-sections"))
        self.assertEqual(VF.CC["admit"][:3], VF.CC["wall"])
        self.assertNotIn("VF_EVIS", VF.WRAP)

    def test_no_scoring_or_partial_freeze(self):
        with mock.patch.object(v2, "check_layouts") as build, mock.patch("sys.stderr"):
            for args in ([], ["--run-evis"], ["--plain-only", "--freeze", "--run-evis"],
                         ["--plain-only", "--freeze", "--only", "rax"], ["--plain-only", "--freeze", "--plugin", "x"]):
                with self.assertRaises(SystemExit):
                    v2.main(args)
            with mock.patch.object(VF, "looks", return_value=[{}]), self.assertRaises(SystemExit):
                v2.main(["--plain-only", "--freeze"])
            build.assert_not_called()
        for api in (VF.score, VF.evis, VF.evis_key, VF.evis_environment):
            self.assertIs(api, v2.forbidden)

    def test_bad_layouts_stop_freeze(self):
        name = next(iter(ROWS))
        expected = ROWS[name]["expected_checksum"]
        program = VF.Program(Path("/unused"))
        # Nothing is linked or executed. Exercise both a duplicated image
        # and a result mismatch in the last layout before admitting any row.
        with (
            mock.patch.object(VF, "programs", return_value={(name, "wall"): program}),
            mock.patch.object(VF, "data", return_value=None),
            mock.patch.object(VF.Program, "ordered", side_effect=lambda seed: seed),
            mock.patch.object(VF, "sha256", return_value="identical") as sha,
            mock.patch.object(VF, "result", side_effect=lambda path, *_: "wrong" if path == 24 else expected),
            mock.patch.object(VF, "plain") as freeze,
        ):
            with self.assertRaisesRegex(VF.Failed, "distinct lld layouts"):
                v2.main(["--plain-only", "--freeze"])
            sha.side_effect = str
            with self.assertRaisesRegex(VF.Failed, name):
                v2.main(["--plain-only", "--freeze"])
            freeze.assert_not_called()

    def test_no_plugin_artifacts(self):
        builds = v2.cache() / "build"
        self.assertFalse(any(builds.rglob("*.evis-lock.json")))
        for path in builds.glob("**/about.json"):
            with self.subTest(path):
                self.assertTrue(path.parent.name.startswith("pure-"))
                meta = json.loads(path.read_text())
                self.assertEqual(meta["changed"], {})
                self.assertEqual(meta["said"], [])


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Offline roster and blindness checks, plus evidence checks on the freeze host."""
import collections
import hashlib
import json
import os
import sys
import tomllib
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evis_bench import val_fresh as v1, val_fresh_v2 as v2, val_fresh_v3 as v3, val_fresh_v4 as v4  # noqa: E402

VF = v4.vf
MANIFEST = VF.read_manifest(v4.MANIFEST)
ROWS = MANIFEST["workloads"]
V3 = v3.vf.read_manifest(v3.MANIFEST)
LIBRARIES = """sux qfilter libart earcutr differential-equations libtess2 splr mwmatching lemon
sorting_rs wikisort fuzzy-matcher ksw2 statrs kiddo gsl koto_runtime pest tinyexpr
bnum bearssl chfft adpcm minimp3 prost c-ares exr snappy""".split()


class Manifest(unittest.TestCase):
    def test_roster(self):
        ordered = sorted(ROWS.values(), key=lambda w: w["spec_row"])
        self.assertEqual([w["spec_row"] for w in ordered], list(range(1, 29)))
        self.assertEqual([w["library"] for w in ordered], LIBRARIES)
        self.assertEqual(collections.Counter(w["lang"] for w in ordered), {"rust": 17, "cpp": 2, "c": 9})
        domains = collections.Counter(w["domain"] for w in ordered)
        self.assertEqual(set(domains), {w["domain"].removesuffix(" (C)") for w in V3["workloads"].values()})
        self.assertEqual(len(domains), 11)
        self.assertEqual(sorted(domains.values()), [2]*5 + [3]*6)
        self.assertEqual(round(100 * sum(w["lang"] != "rust" for w in ordered) / len(ordered), 1), 39.3)
        self.assertEqual(len({w["sha256"] for w in ordered}), 28)
        for name, w in ROWS.items():
            self.assertNotRegex(f"{name} {w['library']}".lower(), r"hash|crc|adler|sha\d|md[45]|blake|xxh|sip|murmur|fnv|checksum|digest")

    def test_no_overlap(self):
        self.assertEqual(v4.OPEN, {"corpus_tiers.json": 84, "train_cc_manifest.json": 12,
                                   "val_fresh_manifest.json": 28, "val_fresh_v2_manifest.json": 28,
                                   "val_fresh_v3_manifest.json": 28})
        dev = VF.read_manifest(v4.HERE / "corpus_tiers.json")["workloads"]
        self.assertEqual(collections.Counter(r["split"] for r in dev.values()), {"train": 25, "val": 28, "val2": 31})
        self.assertEqual(sum(v4.OPEN.values()), 180)
        v4.check_overlap(ROWS)
        # Exercise all five checks, including alternate spellings, credited
        # secondary crates and a workload name disguised with a suffix.
        for alias in ("image_webp", "GIF", "qoi", "texture2ddecoder", "libtommath", "tre_regex_batch",
                      "smoltcp", "geo_types", "cadical", "ML_KEM", "mpack", "hickory_proto", "fluxsort_keys_other",
                      "spade", "realfft", "crypto-bigint", "quadsort", "minilp", "serde_core"):
            with self.subTest(alias), self.assertRaisesRegex(VF.Failed, "overlap"):
                v4.check_overlap({"novel_task": {"library": alias, "sha256": "unused"}})
        with self.assertRaisesRegex(VF.Failed, "overlap"):
            v4.check_overlap({"novel_task": {"sha256": next(iter(V3["workloads"].values()))["sha256"]}})

    def test_schema_and_gates(self):
        self.assertEqual(MANIFEST.keys(), V3.keys())
        self.assertEqual(MANIFEST["schema"], "evis.val_fresh.v1")
        self.assertEqual(MANIFEST["base_flags"], V3["base_flags"])
        self.assertEqual(MANIFEST["toolchain"].keys(), V3["toolchain"].keys())
        self.assertEqual(MANIFEST["toolchain"]["rust"], "nightly-2026-08-15")
        self.assertEqual(MANIFEST["admission"], {"own_crate_ir_pct_min": 50, "alloc_ir_pct_max": 20, "plain_ms": [0.2, 15]})
        for name, w in ROWS.items():
            with self.subTest(name):
                self.assertRegex(name, r"^[a-z0-9]+(_[a-z0-9]+)+$")
                self.assertRegex(w["sha256"], r"^[a-f0-9]{64}$")
                self.assertRegex(w["expected_checksum"], r"^[a-f0-9]{16}$")
                self.assertGreater(w["plain_ir"], 0)
                self.assertGreaterEqual(w["own_crate_ir_pct"], 50)
                self.assertTrue(0 <= w["alloc_ir_pct"] <= 20)
                self.assertTrue(0.2 <= w["plain_ms"] <= 15)
                self.assertEqual(VF.verdict(w), [])
                self.assertEqual(w["ir_by"]["own"], w["own_crate_ir_pct"])
                self.assertAlmostEqual(sum(w["ir_by"].values()), 100, delta=0.05)
        row = next(iter(ROWS.values()))
        for key, value in (("plain_ms", 0.199), ("plain_ms", 15.001), ("own_crate_ir_pct", 49.99), ("alloc_ir_pct", 20.01)):
            self.assertTrue(VF.verdict({**row, key: value}))

    def test_pins(self):
        v4.check_rust(ROWS)
        self.assertRegex(MANIFEST["frozen"]["date"], r"^\d{4}-\d{2}-\d{2}$")
        self.assertEqual(MANIFEST["frozen"]["harness_sha256"], VF.harness_files())
        cargo, lock = [tomllib.loads((v4.SOURCES / "rust" / f).read_text()) for f in ("Cargo.toml", "Cargo.lock")]
        self.assertEqual(cargo["profile"]["release"]["opt-level"], 3)
        self.assertEqual(set(cargo["dependencies"]), {w["library"] for w in ROWS.values() if w["lang"] == "rust"})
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
                    for src in w["harness"] + w.get("headers", []):
                        self.assertTrue((v4.SOURCES / "cc" / src).is_file())
                    archive = v4.cache() / "downloads" / (w["name"] + ".tar.gz")
                    if archive.is_file():
                        self.assertEqual(VF.sha256(archive), w["sha256"])

    def test_archive_lock(self):
        v4.check_archives(ROWS)
        changed = {**ROWS, "ksw2_events": {**ROWS["ksw2_events"], "sha256": "0" * 64}}
        with self.assertRaisesRegex(VF.Failed, "source pins"):
            v4.check_archives(changed)

    def test_plain_build_inputs(self):
        for flavour in ("wall", "admit"):
            self.assertIn("-Ctarget-feature=-bmi2", VF.RUST[flavour])
            self.assertNotIn(v4.SCALAR, v3.vf.RUST[flavour])
        self.assertIn("#undef __amd64__", (v4.SOURCES / "cc/art_routes.c").read_text())
        deps = tomllib.loads((v4.SOURCES / "rust/Cargo.toml").read_text())["dependencies"]
        self.assertFalse(deps["kiddo"]["default-features"])
        self.assertNotIn("simd", deps["kiddo"].get("features", []))
        self.assertIn("-DMINIMP3_NO_SIMD", ROWS["minimp3_frames"]["flags"])
        self.assertIn("-DSNAPPY_HAVE_SSE2=0", ROWS["snappy_raster"]["flags"])
        self.assertEqual(ROWS["ksw2_events"]["sources"], ["ksw2_gg.c"])
        self.assertIn("-DBR_USE_INTRINSICS=0", ROWS["bearssl_public"]["flags"])
        for name, row in ROWS.items():
            if row["lang"] != "rust":
                self.assertTrue(all(x.startswith(("-D", "-std=")) or x == "-fwrapv" for x in row["flags"]), name)
                self.assertNotRegex(" ".join(row["sources"]).lower(), r"sse|avx|asm")
        for path in v4.SOURCES.rglob("*"):
            if path.suffix in {".rs", ".c", ".cpp", ".h"}:
                self.assertNotRegex(path.read_text().lower(), r"avx2|_mm256|__m256|__asm__|\basm[!(]|use_asm_x86_64")

    def test_checksums(self):
        frozen = {n: w["expected_checksum"] for n, w in ROWS.items()}
        self.assertEqual(VF.digest(frozen), "8d61f567269647246d9a1c9328d22662a660531a7ecaa1e209d2d5ca9ababda1")
        self.assertEqual(VF.FINAL["orders"] * len(frozen), 672)
        evidence = v4.cache() / f"layouts-{VF.digest(MANIFEST)}.json"
        if evidence.exists():
            self.assertEqual(len(json.loads(evidence.read_text())), 28)
            self.assertEqual(json.loads(evidence.read_text()), {n: [x] * 24 for n, x in frozen.items()})
            self.assertTrue((v4.cache() / "ledger.jsonl").is_file())


class Blindness(unittest.TestCase):
    def test_isolated_runner(self):
        self.assertNotEqual(VF.MANIFEST, v1.MANIFEST)
        self.assertNotEqual(VF.SOURCES, v1.SOURCES)
        self.assertEqual(VF.cache(), Path.home() / ".cache/evis-val-fresh-v4")
        self.assertNotEqual(VF.cache(), v1.cache())
        self.assertNotEqual(VF.cache(), v2.cache())
        self.assertNotEqual(VF.cache(), v3.cache())
        self.assertEqual(VF.looks(), [])
        ledger = v4.cache() / "ledger.jsonl"
        if ledger.exists():
            self.assertEqual(ledger.read_bytes(), b"")
        self.assertEqual(v1.MS, (0.1, 20.0))
        self.assertEqual(VF.MS, (0.2, 15.0))
        self.assertEqual(VF.CC["wall"], ("-O3", "-march=native", "-ffunction-sections"))
        self.assertEqual(VF.CC["admit"][:3], VF.CC["wall"])
        self.assertNotIn("VF_EVIS", VF.WRAP)
        self.assertEqual(VF.EVIS, "")

    def test_guard_never_echoes_identities(self):
        row = {"private_example": {"library": "external-sample", "sha256": "a" * 64}}
        key = hashlib.sha256(b"external_sample").hexdigest().encode()
        with (mock.patch.dict(os.environ, EVIS_SEALED_GUARD="/unused.sha256"),
              mock.patch.object(Path, "is_file", return_value=True),
              mock.patch.object(Path, "read_bytes") as read):
            read.return_value = b"0" * 64 + b"\n"
            self.assertTrue(v4.check_sealed(row))
            for payload in (key, b"a"*64, b"not a digest", b""):
                read.return_value = payload
                with self.assertRaises(VF.Failed) as caught:
                    v4.check_sealed(row)
                self.assertIn(str(caught.exception), ("blind guard overlap", "invalid blind digest guard"))

    def test_guard_if_available(self):
        # With no guard installed, report no attestation. Never read a raw roster.
        checked = v4.check_sealed(ROWS)
        self.assertEqual(checked, "EVIS_SEALED_GUARD" in os.environ or (v4.HERE / "sealed_guard.sha256").exists())

    def test_public_inputs_only(self):
        # Record all data files read by the live overlap check. The guard
        # has its own API and cannot be discovered by traversing other splits.
        roots = [v4.HERE / name for name in v4.OPEN]
        cache = Path.home() / ".cache"
        for split in ("train", "val", "val2"):
            roots.append(cache / "evis-dev84-cache/sources" / split)
        for split in ("train_cc", "val_fresh", "val_fresh_v2", "val_fresh_v3"):
            roots.append(v4.HERE / (split + "_src"))
            roots.append(cache / ("evis-" + split.replace("_", "-")) / "vendor")
        original = Path.open

        def checked_open(path, *args, **kwargs):
            self.assertTrue(any(path.is_relative_to(root) for root in roots))
            return original(path, *args, **kwargs)

        v4.open_dependencies.cache_clear()
        with mock.patch.object(Path, "open", checked_open):
            v4.check_overlap(ROWS)

    def test_modified_inputs(self):
        for field, value in (("sha256", "0"*64), ("own", ["sux", "std"]), ("flags", [])):
            with self.subTest(field=field), self.assertRaises(VF.Failed):
                v4.check_rust({**ROWS, "sux_rank": {**ROWS["sux_rank"], field: value}})
        with (mock.patch.object(v4, "check_layouts") as build, mock.patch("sys.stderr"),
              mock.patch.dict(os.environ, VF_EVIS="invalid"), self.assertRaises(SystemExit)):
            v4.main(["--plain-only", "--freeze"])
        build.assert_not_called()

    def test_no_scoring_or_partial_freeze(self):
        with mock.patch.object(v4, "check_layouts") as build, mock.patch("sys.stderr"):
            for args in ([], ["--run-evis"], ["--plain-only", "--freeze", "--run-evis"],
                         ["--plain-only", "--freeze", "--only", "yada"], ["--plain-only", "--freeze", "--plugin", "x"]):
                with self.assertRaises(SystemExit):
                    v4.main(args)
            with mock.patch.object(VF, "looks", return_value=[{}]), self.assertRaises(SystemExit):
                v4.main(["--plain-only", "--freeze"])
            build.assert_not_called()
        for api in (VF.score, VF.evis, VF.evis_key, VF.evis_environment, VF.plugin_path):
            self.assertIs(api, v4.forbidden)
            with self.assertRaisesRegex(RuntimeError, "blind"):
                api()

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
                v4.main(["--plain-only", "--freeze"])
            sha.side_effect = str
            with self.assertRaisesRegex(VF.Failed, name):
                v4.main(["--plain-only", "--freeze"])
            freeze.assert_not_called()

    def test_no_plugin_artifacts(self):
        builds = v4.cache() / "build"
        for pattern in ("*.evis-lock.json", "evis.sh", "libevis.so"):
            self.assertFalse(any(builds.rglob(pattern)))
        for path in builds.glob("**/about.json"):
            with self.subTest(path):
                self.assertTrue(path.parent.name.startswith("pure-"))
                meta = json.loads(path.read_text())
                self.assertEqual(meta["changed"], {})
                self.assertEqual(meta["said"], [])


if __name__ == "__main__":
    unittest.main()

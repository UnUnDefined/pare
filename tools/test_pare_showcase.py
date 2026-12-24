#!/usr/bin/env python3
"""Tests of tools/pare_showcase.

    python3 -B tools/test_pare_showcase.py [Numbers] [Outputs] [Runner]

  Numbers   the statistics, the tables and the command line, without any build
  Outputs   the inputs are the same every time, and what the baseline computes is what other software computes: Python's zlib, binascii,
            json, tomllib and integers. That is what makes golden.json worth comparing with
  Runner    the real command with real builds, in a folder of its own. Uses builds that are already there, else makes them (about 10 minutes)
"""
import binascii
import collections
import contextlib
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import tomllib
import unittest
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "pare_showcase"))
import run_showcase as rs  # noqa: E402

RUNNER = HERE / "pare_showcase/run_showcase.py"


def made_up():
    """Results as the runner gathers them: one workload that got faster, one slower, one that only moved, one without a size."""
    ms = 1_000_000
    samples = {"hex_codec": {"baseline": [[30 * ms, 31 * ms]] * 6, "pare-safe": [[10 * ms, 12 * ms]] * 6}, "http": {"baseline": [[10 * ms]] * 6, "pare-safe": [[11 * ms]] * 6},
               "jpeg": {"baseline": [[40 * ms]] * 6, "pare-safe": [[36 * ms]] * 6}, "bigint": {"baseline": [[20 * ms], [30 * ms]] * 3, "pare-safe": [[21 * ms], [29 * ms]] * 3}}
    counts = {"hex_codec": (500, 100), "http": (300, 330), "jpeg": (700, 700), "bigint": (90, 80)}
    r = {"modes": ["baseline", "pare-safe"], "machine": {"cpu": "a processor", "system": "Linux", "rustc": "rustc 1", "commit": "abc"}, "sizes": {**dict.fromkeys(rs.WORKLOADS, 16 << 20), "bigint": None},
         "time": {"settings": {"layouts": 6, "rounds": 1, "repeats": 2, "cpu": 0, "hashes": True}, "samples": samples},
         "count": {n: {"baseline": {"instructions": a * ms}, "pare-safe": {"instructions": b * ms}} for n, (a, b) in counts.items()},
         "compile": {"baseline": [{"seconds": s, "cpu": 19} for s in (30, 20, 50)], "pare-safe": [{"seconds": s, "cpu": 20.9} for s in (22, 23, 22)]},
         "hand_written": {"memchr": ["avx2.rs"], "jpeg-decoder": ["ssse3.rs"]},
         "build": {"look": {"build": {"seconds": 30}}, "pare-safe": {"proving": {"seconds": 90}, "build": {"seconds": 22}}},
         "certificates": {"pare-safe": {"kernels": {"proved": 17, "of": 17, "solver_queries": 1}, "loops": {"hex_encode": {"loops": 1, "new_instructions": ["vpshufb"]}}}}}
    return {**r, "summary": rs.summary(r)}


class Numbers(unittest.TestCase):
    def test_compare(self):
        r = rs.compare([[30, 40], [32, 50], [31, 31]], [[10, 99], [10, 12], [10, 10]])
        self.assertEqual((r["before_ns"], r["after_ns"], r["speedup"]), (31, 10, 3.1), "best run per link order, median over the orders")
        self.assertTrue(3.0 <= r["low"] <= 3.1 <= r["high"] <= 3.2)
        self.assertEqual(r, rs.compare([[30, 40], [32, 50], [31, 31]], [[10, 99], [10, 12], [10, 10]]), "the same samples give the same interval")

    def test_luck_is_no_win(self):
        """Link orders that differ more than the two programs do."""
        wide = [[x] for x in (90, 110, 95, 105, 100, 92, 108, 99)]
        r = rs.compare(wide, [[x[0] * 0.99] for x in wide])
        self.assertLess(r["low"], 1)
        self.assertEqual(rs.verdict(r), "same")

    def test_same_instructions_is_no_win(self):
        r = rs.compare([[100]] * 5, [[80]] * 5)
        self.assertEqual(rs.verdict(r), "faster")
        self.assertEqual(rs.verdict(r, 1_000_000, 1_000_100), "same", "only the addresses can be different")
        self.assertEqual(rs.verdict(rs.compare([[80]] * 5, [[100]] * 5), 100, 90), "slower")

    def test_tables(self):
        text = rs.markdown(made_up())
        for block in re.findall(r"(?:^\|.*\n)+", text, re.M):
            widths = {line.count("|") for line in block.splitlines()}
            self.assertEqual(len(widths), 1, block)
        time = text.split("### Instructions")[0]
        self.assertIn("**30.0 ms → 10.0 ms (3.00×)** | 559 MB/s → 1.68 GB/s", time)
        self.assertIn("| 10.0 ms → 11.0 ms (0.91×), slower |", time, "a loss is in the table, and called one")
        self.assertIn("| 40.0 ms → 36.0 ms (1.11×) |", time, "not bold: it runs the same instructions")
        self.assertIn("| n/a |", time)
        self.assertIn(f"| **Geometric mean of all rows** |  | **{(3 * 10 / 11 * 40 / 36 * 25 / 25) ** 0.25:.2f}×** |", time, "losses count too")
        self.assertIn("| **Geometric mean of the rows with a crate** |", time)
        self.assertIn("500.0 M → 100.0 M (5.00×)", text)
        self.assertIn("20.0 s → 22.0 s (1.10×)", text)
        self.assertIn("Best of 3 clean builds with one job. The slowest took up to 2.5 times as long", text)
        self.assertIn("2.0 min", text)
        self.assertIn("picked, not drawn", text)
        self.assertIn("Known to be open", text)
        self.assertIn("in both builds: `memchr`.", text)
        self.assertNotRegex(text, r"nan|None|\binf\b")

    def test_a_textbook_loop_does_not_lift_the_mean_of_the_crates(self):
        mean = lambda text, what: re.search(rf"Geometric mean of {what}\*\* \|  \| (\S+) ", text)[1]  # noqa: E731
        r = made_up()
        before = rs.markdown(r)
        self.assertEqual(mean(before, "the rows with a crate"), mean(before, "all rows"))
        r["time"]["samples"]["crc32c"] = {"baseline": [[90_000_000]] * 6, "pare-safe": [[3_000_000]] * 6}
        after = rs.markdown(r)
        self.assertEqual(mean(after, "the rows with a crate"), mean(before, "all rows"))
        self.assertNotEqual(mean(after, "all rows"), mean(before, "all rows"))

    def test_a_count_is_one_repetition_more(self):
        """What is counted is the work, and not what comes before and after it."""
        seen, real = [], (rs.callgrind, rs.program, rs.certificate, rs.save)
        rs.callgrind = lambda path, n, k: (seen.append(k), (1000 + 70 * k, collections.Counter(work=70 * k, other=1000)))[1]
        rs.program, rs.certificate, rs.save = lambda *a: None, lambda *a: {"functions": ["work"]}, lambda *a: None
        try:
            rows = rs.count(["baseline", "pare-safe"], ["toml"], {})
        finally:
            rs.callgrind, rs.program, rs.certificate, rs.save = real
        self.assertEqual(seen, [2, 1, 2, 1])
        self.assertEqual(rows["toml"]["baseline"]["instructions"], 70)
        self.assertEqual(rows["toml"]["pare-safe"]["kernels"], {"functions": ["work"], "share": 1.0})

    def test_the_placebo_stands_beside_the_counts(self):
        r = made_up()
        self.assertNotIn("lacebo", rs.markdown(r))
        for c in r["count"].values():
            c["placebo"] = c["baseline"]
        text = rs.markdown(r)
        self.assertIn("`cargo build --release` → Placebo", text)
        self.assertIn("not due to a proof", text)
        self.assertIn("| 500.0 M → 100.0 M (5.00×) | 500.0 M → 500.0 M (1.00×) |", text)

    def test_hashes_are_only_claimed_if_compared(self):
        r = made_up()
        r["time"]["settings"]["hashes"] = False
        self.assertNotIn("identical", rs.markdown(r))
        self.assertIn("not compared", rs.markdown(r))

    def test_only_instructions_that_say_something_are_named(self):
        for w in ("vpshufb", "vpmaddubsw", "mulx", "adox", "crc32q", "vpclmulqdq", "pclmulqdq", "vgf2p8affineqb", "vpcmpeqb", "vpmovmskb"):
            self.assertEqual(bool(rs.WORTH_NAMING.match(w)), w != "vpmovmskb", w)
        for w in ("push", "pop", "vmovdqu", "movzbl", "vzeroupper", "vpbroadcastq", "vinserti128", "vptest", "add", "jne"):
            self.assertIsNone(rs.WORTH_NAMING.match(w), w)

    def test_a_fact_with_a_condition_needs_its_test(self):
        for hint, bad in (({"kind": "edge", "requires": []}, False), ({"kind": "version", "requires": ["guard"], "guard": [{"op": "arg"}]}, False),
                          ({"kind": "edge", "requires": ["guard"]}, True), ({"kind": "bit", "requires": ["x < 5"]}, True), ({"kind": "version", "requires": ["guard"], "guard": []}, True),
                          ({"kind": "version", "requires": ["guard", "x < 5"], "guard": [{"op": "arg"}]}, True), ({"kind": "version", "requires": [], "guard": [{"op": "arg"}]}, True)):
            self.assertEqual(rs.untested(hint), bad, hint)

    def test_marks_in_a_readme(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "README.md"
            f.write_text(f"# Before\n{rs.BEGIN}\nold\n{rs.END}\nafter\n")
            rs.place(f, "new\n")
            rs.place(f, "new\n")
            self.assertEqual(f.read_text(), f"# Before\n{rs.BEGIN}\nnew\n{rs.END}\nafter\n")
            other = Path(d) / "other.md"
            for _ in range(2):  # a new file gets the marks, so it can be used again
                rs.place(other, "new\n")
                self.assertEqual(other.read_text(), f"{rs.BEGIN}\nnew\n{rs.END}\n")

    def test_a_readme_without_marks_is_not_overwritten(self):
        """And that is said before anything is built, not after an hour."""
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "README.md"
            for text in ("# Somebody's work\n", f"# Half\n{rs.BEGIN}\n", f"# Wrong way round\n{rs.END}\n{rs.BEGIN}\n"):
                f.write_text(text)
                for new in ("new\n", None):
                    with self.assertRaisesRegex(SystemExit, "nothing was written"):
                        rs.place(f, new)
                r = subprocess.run([sys.executable, "-B", RUNNER, "--all", "--results", str(Path(d) / "results"), "--markdown-out", str(f)], capture_output=True, text=True, timeout=60)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("nothing was written", r.stderr)
                self.assertEqual((f.read_text(), r.stdout), (text, ""))

    def test_command_line(self):
        a = rs.arguments(["--all"])
        self.assertEqual((a.modes, a.steps, a.layouts, a.pin_cpu, a.verify_hashes), (["baseline", "pare-safe", "pare-combined"], list(rs.STEPS), 24, 0, True))
        self.assertEqual(rs.arguments(["--mode", "pare-combined"]).modes, ["baseline", "pare-combined"], "there is always something to compare with")
        self.assertFalse(rs.arguments(["--all", "--no-verify-hashes"]).verify_hashes)
        for wrong in ([], ["--mode", "fast"], ["--all", "--steps", "guess"], ["--all", "--only", "nothing"], ["--all", "--layouts", "0"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                rs.arguments(wrong)

    def test_nothing_large_is_committed(self):
        files = subprocess.run(["git", "-C", HERE, "ls-files", "-co", "--exclude-standard", "pare_showcase"], capture_output=True, text=True, check=True).stdout.split()
        self.assertTrue(files)
        self.assertLess(sum((HERE / f).stat().st_size for f in files), 200_000)

    def test_every_workload_has_a_golden_hash(self):
        g = rs.golden()
        self.assertEqual(set(g["outputs"]), set(rs.WORKLOADS))
        self.assertEqual({w.size for w in rs.WORKLOADS.values() if isinstance(w.size, str)} - set(g["inputs"]), set())
        self.assertTrue(all(re.fullmatch("[0-9a-f]{64}", h) for h in (*g["inputs"].values(), *g["outputs"].values())))

    def test_no_x86_by_hand_in_the_program(self):
        source = "".join(f.read_text() for f in (rs.APP / "src").glob("*.rs"))
        self.assertNotRegex(source, r"core::arch|std::arch|asm!|target_feature|std::simd")


def crc(poly, width):
    """A CRC, lowest bit first, written without looking at crc.rs."""
    table = []
    for i in range(256):
        for _ in range(8):
            i = (i >> 1) ^ (poly if i & 1 else 0)
        table.append(i)

    def run(data):
        c = mask = (1 << width) - 1
        for b in data:
            c = table[(c ^ b) & 255] ^ (c >> 8)
        return c ^ mask
    return run


class Outputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rs.isolate()
        rs.OUT.mkdir(parents=True, exist_ok=True)
        rs.sources()
        rs.build(["baseline"], "wall")
        cls.program = rs.program("wall", "baseline")
        rs.inputs(cls.program)

    def input(self, name):
        return (rs.OUT / "inputs" / name).read_bytes()

    def output(self, name):
        r = subprocess.run([self.program, "run", name, rs.OUT / "inputs", "1"], capture_output=True, check=True)
        self.assertEqual(rs.hashlib.sha256(r.stdout).hexdigest(), rs.golden()["outputs"][name], "golden.json")
        self.assertRegex(r.stderr.decode(), r"^\d+ \d+\n$")
        return r.stdout

    def test_inputs_are_the_same_every_time(self):
        with tempfile.TemporaryDirectory(dir=rs.OUT) as d:
            subprocess.run([self.program, "gen", rs.OUT / "src", d], check=True)
            self.assertEqual({f.name: rs.digest(f) for f in Path(d).iterdir()}, rs.golden()["inputs"])

    def test_the_sources_are_the_pinned_ones(self):
        """Hash every exported file as git does and compare with the tree of the commit."""
        for c in rs.CRATES:
            repo, commit = rs.repository(c), rs.MANIFEST["crates"][c]["commit"]
            tree = {}
            for entry in rs.git(repo, "ls-tree", "-r", "-z", commit).split(b"\0")[:-1]:
                about, name = entry.split(b"\t", 1)
                tree[name] = about.split()[2]
            here = {bytes(f.relative_to(rs.OUT / "src" / c)): f for f in (rs.OUT / "src" / c).rglob("*") if f.is_file() and not f.is_symlink()}
            self.assertTrue(here)
            self.assertLessEqual(here.keys(), tree.keys(), c)
            for name, f in here.items():
                data = f.read_bytes()
                self.assertEqual(rs.hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest().encode(), tree[name], f)

    def test_hex(self):
        data = self.input("payload")[:16 << 20]
        self.assertTrue(self.output("hex_codec") == binascii.hexlify(data) + data)

    def test_checksums(self):
        data = self.input("payload")
        half = data[:16 << 20]
        self.assertEqual(self.output("adler32"), b"%08x" % zlib.adler32(data))
        self.assertEqual(self.output("crc32"), b"%08x" % zlib.crc32(half))
        mine = {n: crc(p, w) for n, p, w in (("crc32c", 0x82F63B78, 32), ("crc64", 0xC96C5795D7870F42, 64))}
        self.assertEqual((mine["crc32c"](b"123456789"), mine["crc64"](b"123456789")), (0xE3069283, 0x995DC9BBDF1939FA), "the check values of the CRC catalogue")
        self.assertEqual(self.output("crc32c"), b"%08x" % mine["crc32c"](half))
        self.assertEqual(self.output("crc64"), b"%016x" % mine["crc64"](half))

    def test_json(self):
        page = self.input("logs")
        self.assertTrue(self.output("json_write") == page, "the page was written by the same crate")
        self.assertEqual(json.loads(self.output("json_parse")), json.loads(page))

    def test_toml(self):
        docs, back = (x.decode().split("\0") for x in (self.input("manifests"), self.output("toml")))
        self.assertEqual(len(docs), len(back))
        seen = {}
        for a, b in zip(docs, back):
            if a not in seen:
                self.assertEqual(tomllib.loads(a), tomllib.loads(b))
            self.assertEqual(seen.setdefault(a, b), b)
        self.assertGreater(len(seen), 20)

    def test_http(self):
        want = []
        for head in self.input("requests").decode().split("\r\n\r\n")[:-1]:
            first, *rest = head.split("\r\n")
            method, path, _ = first.split(" ")
            want.append(f"{method} {path} {{" + ", ".join(f'"{k.lower()}": "{v}"' for k, v in (x.split(": ", 1) for x in rest)) + "}")
        self.assertTrue(self.output("http").decode().splitlines() == want)

    def test_inflate(self):
        self.assertTrue(self.output("inflate") == zlib.decompress(self.input("archive.zlib")))

    def numbers(self, name):
        data, got = self.output(name), []
        while data:
            n = int.from_bytes(data[:8], "little")
            got.append(int.from_bytes(data[8:8 + n], "little"))
            data = data[8 + n:]
        return got

    def test_fermat(self):
        got = self.numbers("fermat")
        self.assertEqual(got, [pow(3, 2 ** p - 2, 2 ** p - 1) for p in (4219, 4253, 4423)])
        self.assertEqual([x == 1 for x in got], [False, True, True], "the last two are Mersenne primes")

    def test_bigint(self):
        got = self.numbers("bigint")
        times = lambda a, b: [[sum(x * y for x, y in zip(row, col)) for col in zip(*b)] for row in a]  # noqa: E731

        def power(m, n):
            if n == 1:
                return m
            half = power(m, n // 2)
            return times(times(half, half), m) if n % 2 else times(half, half)
        self.assertEqual(got[0], math.factorial(100_000))
        self.assertEqual(got[1], power([[1, 1], [1, 0]], 2_000_000)[0][1])
        self.assertEqual(got[2:], [x for row in power([[2, 3, 5], [7, 11, 13], [17, 19, 23]], 60_000) for x in row])

    def test_markdown_and_jpeg(self):
        """Nothing in Python's library reads these. The result has at least the right form."""
        html = self.output("markdown").decode()
        self.assertGreater(html.count("<p>"), 10_000)
        self.assertGreater(html.count("<h2"), 100)
        self.assertEqual(len(self.output("jpeg")), rs.WORKLOADS["jpeg"].size)


class Runner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rs.isolate()
        cls.dir = tempfile.TemporaryDirectory(dir=rs.ROOT / "target")
        cls.at = Path(cls.dir.name)
        cls.common = ["--results", str(cls.at / "results"), "--only", "hex_codec", "--only", "crc32c", "--only", "json_write"]
        r = cls.run_it("--mode", "pare-safe", "--steps", "sources,build,verify,time,report", "--layouts", "3", "--rounds", "1", "--repeats", "2",
                       "--json-out", str(cls.at / "out.json"), "--markdown-out", str(cls.at / "out.md"))
        cls.said, cls.code = r.stdout + r.stderr, r.returncode
        cls.results = json.loads((cls.at / "out.json").read_text()) if not r.returncode else None

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    @classmethod
    def run_it(cls, *args):
        return subprocess.run([sys.executable, "-B", RUNNER, *cls.common, *args], capture_output=True, text=True)

    def setUp(self):
        self.assertEqual(self.code, 0, self.said[-3000:])

    def test_from_one_command_to_the_table(self):
        self.assertIn("6 outputs, 0 wrong", self.said)
        self.assertIn("checkouts with changes: none", self.said)
        text = (self.at / "out.md").read_text()
        for n in ("hex_codec", "crc32c", "json_write"):
            self.assertIn(rs.WORKLOADS[n].title, text)
            for m in ("baseline", "pare-safe"):
                self.assertEqual([len(x) for x in self.results["time"]["samples"][n][m]], [2, 2, 2])
        self.assertIn("`vpshufb`", text)

    def test_the_kernels_do_something(self):
        """The one effect that is too large to drown on a busy machine: CRC-32C took a fourteenth of the time, and here a quarter will do."""
        self.assertGreater(self.results["summary"]["crc32c"]["pare-safe"]["low"], 4)

    def test_link_orders_are_different_programs_with_the_same_result(self):
        names = []
        for seed in (1, 2, 1):
            path = rs.link("wall", "pare-safe", seed, self.at / f"order-{len(names)}")
            rs.execute(path, "adler32", 1, want=rs.golden()["outputs"]["adler32"])
            names.append([x.split()[-1] for x in subprocess.run(["nm", "-n", path], capture_output=True, text=True, check=True).stdout.splitlines() if " t " in x or " T " in x])
        self.assertNotEqual(names[0], names[1])
        self.assertEqual(sorted(names[0]), sorted(names[1]))
        self.assertEqual(names[0], names[2], "a seed is an order")

    def test_one_wrong_byte_ends_the_run(self):
        fake = self.at / "fake"
        fake.write_text("#!/bin/bash\necho '5 5' >&2; printf wrong\n")
        fake.chmod(0o755)
        self.assertEqual(rs.execute(fake, "adler32", 1)[0], [(5, 5)])
        with self.assertRaisesRegex(SystemExit, "WRONG OUTPUT"):
            rs.execute(fake, "adler32", 1, want=rs.golden()["outputs"]["adler32"])

    def test_a_plan_that_was_changed_is_noticed(self):
        work = rs.OUT / "wall/pare-safe"
        c = rs.certificate("pare-safe")
        self.assertEqual(c["kernels"]["proved"], c["kernels"]["of"])
        self.assertLessEqual({"hex_encode", "hex_decode", "adler4"}, c["loops"].keys())
        plan = json.loads((work / "x86_plan.json").read_text())
        plan["entries"][0]["min"] += 1
        with tempfile.TemporaryDirectory(dir=self.at) as d:
            for name in ("x86_proofs.json", "x86.jsonl"):
                os.symlink(work / name, Path(d) / name)
            (Path(d) / "x86_plan.json").write_text(json.dumps(plan))
            out, rs.OUT = rs.OUT, Path(d) / "out"
            (rs.OUT / "wall").mkdir(parents=True)
            os.symlink(d, rs.OUT / "wall/pare-safe")
            try:
                with self.assertRaisesRegex(SystemExit, "does not belong to its proof"):
                    rs.certificate("pare-safe")
            finally:
                rs.OUT = out

    def test_other_code_means_another_build(self):
        self.assertNotEqual(rs.key("wall"), rs.key("count"))
        self.assertEqual(rs.key("wall"), json.loads((rs.OUT / "wall/pare-safe/stage.json").read_text())["key"])

    def test_no_checkout_was_touched(self):
        self.assertEqual(rs.dirty(), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)

#!/usr/bin/env python3
"""Does the quick way of dev84.py and evis_test.py leave out anything that it must not?

    python3 -B tools/test_evis_wg0b_dev84_speed.py [Class.test ...]

`Digests` and `Harness` build a program with two workloads, `one` and `two`, and two libraries, one for each. Then they change single bits in what it is linked
from, and look at who is measured again. Both programs really run, under Callgrind and under the clock.
"""
import collections
import concurrent.futures
import contextlib
import importlib.util
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import evis_test  # noqa: E402
from evis_bench import dev84, dev84_cache as dc, dev84_select as ds, dev84_timer as dt  # noqa: E402
from pare_thinlto import adaptive_layout as al  # noqa: E402

WORK = ROOT / "target/evis-dev84/test"
FAST = os.environ.get("EVIS_TEST_TIER") == "fast"
OURS = [TOOLS / "evis_bench" / f"{n}.py" for n in ("dev84", "dev84_cache", "dev84_select", "dev84_timer")] + [TOOLS / "evis_test.py", Path(__file__)]

IN_TEXT, IN_TABLE, IN_LEFT, IN_RIGHT = 0x12345677, 0x0BADC0DE, 0x22334455, 0x33445567  # numbers that are easy to find in a file
FILES = {
    "Cargo.toml": '[package]\nname = "workloads"\nversion = "0.1.0"\nedition = "2021"\n[dependencies]\nleft = { path = "left" }\nright = { path = "right" }\n[profile.release]\ncodegen-units = 1\n[workspace]\n',
    "src/main.rs": """
static TABLE: [u32; 64] = { let mut t = [0u32; 64]; let mut i = 0; while i < 64 { t[i] = %d + 977 * i as u32; i += 1; } t };
#[inline(never)]
fn work_one(n: u64) -> u64 {
    (0..n).fold(0u64, |a, i| left::f(a ^ TABLE[(a as usize ^ i as usize) & 63] as u64).wrapping_mul(%d))
}
#[inline(never)]
fn work_two(n: u64) -> u64 {
    (0..n).fold(1u64, |a, i| right::g(a.rotate_left(5) ^ i))
}
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n = std::hint::black_box(if std::env::var("REPS").is_ok() { 200_000 } else { 2_000 });
    let reps = std::env::var("REPS").map_or(1, |x| x.parse::<usize>().unwrap());
    let mut each = Vec::new();
    let mut result = 0;
    for _ in 0..reps {
        let start = std::time::Instant::now();
        result = if args[1] == "one" { work_one(n) } else { work_two(n) };
        each.push(start.elapsed().as_nanos());
    }
    let first = each[0];
    let rest = if reps > 1 { &mut each[1..] } else { &mut each[..] };
    rest.sort();
    eprintln!("{} {}", first, rest[rest.len() / 2]);
    // The number of turns is another one for the clock, so what is printed must not depend on it. Only a wrong constant shows.
    println!("{} {}", args[1], if args[1] == "one" { work_one(3) } else { work_two(3) } + result * 0);
}
""" % (IN_TABLE, IN_TEXT),
    "left/Cargo.toml": '[package]\nname = "left"\nversion = "0.1.0"\nedition = "2021"\n',
    "left/src/lib.rs": "#[inline(never)]\npub fn f(a: u64) -> u64 { a.wrapping_mul(%d) }\n" % IN_LEFT,
    "right/Cargo.toml": '[package]\nname = "right"\nversion = "0.1.0"\nedition = "2021"\n',
    "right/src/lib.rs": "#[inline(never)]\npub fn g(a: u64) -> u64 { a.wrapping_mul(%d) }\n" % IN_RIGHT,
}
NEEDS = {"one": {"workloads", "left"}, "two": {"workloads", "right"}}


def folder():
    WORK.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=WORK)


class Small(dc.Cache):
    """A cache with the small program in the place of the 84 workloads. `arms`: what the next arm is."""

    def __init__(self, root, plain):
        super().__init__(root)
        self.the_plain, self.the_arm, self.asked, self.made = plain, plain, [], []

    def sources(self, split):
        return self.root

    def dependencies(self, split):
        return {}

    def plain(self, split, flavour, workers=1, pool=None):
        return self.the_plain

    def arm(self, split, flavour, arm, workers=1, pool=None, fresh=False):
        self.made.append(fresh)
        return self.the_arm

    def counted(self, split, entry, name, fresh=False):
        row, known = super().counted(split, entry, name, fresh)
        self.asked.append((name, "old" if entry == self.the_plain else "new", "known" if known else "counted"))
        return row, known


class Program(unittest.TestCase):
    """Builds the small program once. `self.entry(flips)` is a copy of it with changed bits, linked again."""

    @classmethod
    def setUpClass(cls):
        cls.temporary = folder()
        cls.root = Path(cls.temporary.name)
        cls.addClassCleanup(cls.temporary.cleanup)
        package = cls.root / "package"
        for name, text in FILES.items():
            f = package / name
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(text)
        subprocess.run(["cargo", "generate-lockfile", "--offline"], cwd=package, check=True, capture_output=True)
        with dc.Cache(cls.root / "tools") as c:
            cls.first = cls.root / "first"
            dc.cargo(package, cls.first / "target", c.tools(), dc.FLAVOURS["count"], keep=cls.first / "relink")
        cls.finish(cls.first)

    @staticmethod
    def finish(entry):
        args = [a.replace("@KEEP@", str(entry / "relink")) for a in (entry / "relink/args").read_text().splitlines()]
        args[args.index("-o") + 1] = str(entry / "workloads")
        subprocess.run(["cc", *args], check=True, capture_output=True)
        (entry / ".ready").write_text(json.dumps({"sha256": dc.sha256(entry / "workloads"), "rebuilt": ["left", "workloads"], "seed": "plain", "build_seconds": 0.0}))

    def entry(self, *changes):
        """`changes`: functions of the folder with the files for the linker."""
        entry = Path(tempfile.mkdtemp(dir=self.root)) / "arm"
        shutil.copytree(self.first / "relink", entry / "relink")
        for change in changes:
            change(entry / "relink")
        self.finish(entry)
        return entry

    def digests(self, entry):
        got, why = ds.code_digests(entry / "relink", ["one", "two"], ds.packages_of(self.first / "target", dc.TRIPLE), NEEDS)
        self.assertEqual(why, {})
        return got

    @staticmethod
    def file(relink, pattern):
        f, = (f for f in relink.glob(pattern) if f.suffix != ".o" or b"work_one" in f.read_bytes())  # there is a second small one, for the allocator
        return f

    @classmethod
    def flip(cls, pattern, number, bit=0):
        """Another bit in the only place where `number` is."""
        def change(relink):
            f = cls.file(relink, pattern)
            data = bytearray(f.read_bytes())
            assert data.count(number.to_bytes(4, "little")) == 1, (f, hex(number))
            at = data.index(number.to_bytes(4, "little"))
            data[at] ^= 1 << bit
            f.write_bytes(data)
        return change

    MAIN = "*-workloads*.rcgu.o"
    TEXT, TABLE = (MAIN, IN_TEXT), (MAIN, IN_TABLE)
    LEFT, RIGHT = ("*-libleft*.rlib", IN_LEFT), ("*-libright*.rlib", IN_RIGHT)


class Digests(Program):
    def test_one_bit_changes_the_digest_of_who_can_reach_it(self):
        before = self.digests(self.first)
        self.assertEqual(self.digests(self.entry()), before, "a copy is the same")
        self.assertNotEqual(before["one"], before["two"])
        for what, (pattern, number), hit, other in (("code", self.TEXT, "one", "two"), ("a constant", self.TABLE, "one", "two"), ("a library", self.LEFT, "one", "two"), ("the other library", self.RIGHT, "two", "one")):
            seen = {before[hit]}
            for bit in range(3):
                after = self.digests(self.entry(self.flip(pattern, number, bit)))
                self.assertNotIn(after[hit], seen, what)
                self.assertEqual(after[other], before[other], what)
                seen.add(after[hit])

    def test_a_relocation_counts(self):
        """The code is the same, but it reads another place of the table, or calls something else."""
        before = self.digests(self.first)
        for field in (8, 16):  # the symbol, the addend
            def change(relink):
                f = self.file(relink, self.MAIN)
                data, elf = bytearray(f.read_bytes()), ds.Elf(f.read_bytes())
                section, = {s for _, _, _, s, _, _ in [x for n, x in enumerate(elf.symbols) if "work_one" in elf.symbol_name(n)]}
                rela, = [s for s in elf.sections if s[1] == ds.RELA and s[7] == section]
                at = rela[4] + (12 if field == 8 else 16)  # the upper half of the info is the symbol
                data[at] ^= 1
                f.write_bytes(data)
            relink = Path(tempfile.mkdtemp(dir=self.root)) / "relink"
            shutil.copytree(self.first / "relink", relink)
            change(relink)
            got, _ = ds.code_digests(relink, ["one", "two"], ds.packages_of(self.first / "target", dc.TRIPLE), NEEDS)
            self.assertNotEqual(got["one"], before["one"])
            self.assertEqual(got["two"], before["two"])

    def test_how_it_is_linked_and_what_else_is_linked_counts_for_everybody(self):
        before = self.digests(self.first)

        def words(relink):
            f = relink / "args"
            f.write_text(f.read_text() + "-Wl,-z,now\n")
        after = self.digests(self.entry(words))
        self.assertTrue(all(after[w] != before[w] for w in before))
        with mock.patch.object(ds, "c_library", lambda: {"libc.so.6": "another"}):
            after = self.digests(self.first)
        self.assertTrue(all(after[w] != before[w] for w in before))
        got, _ = ds.code_digests(self.first / "relink", ["one", "two"], ds.packages_of(self.first / "target", dc.TRIPLE), NEEDS, ["another rustc"])
        self.assertTrue(all(got[w] != before[w] for w in before))

    def test_only_the_notes_of_rustc_are_left_out(self):
        """lib.rmeta says how a library was compiled, for instance with which plugin. No bit of it gets into the program."""
        def change(relink):
            f = self.file(relink, "*-libleft*.rlib")
            data = f.read_bytes()
            (_, body), = [m for m in ds.members(data) if m[0].startswith("lib.rmeta") and len(m[1]) > 500][:1]
            at = data.index(body) + len(body) // 2
            f.write_bytes(data[:at] + bytes([data[at] ^ 1]) + data[at + 1:])
        entry = self.entry(change)
        self.assertNotEqual(dc.sha256(self.file(entry / "relink", "*-libleft*.rlib")), dc.sha256(self.file(self.first / "relink", "*-libleft*.rlib")))
        self.assertEqual(self.digests(entry), self.digests(self.first))
        self.assertEqual(dc.sha256(entry / "workloads"), dc.sha256(self.entry() / "workloads"), "the program is the same")

    def test_a_library_that_nobody_expected(self):
        """`one` does not say that it uses `right`. If a symbol leads there, it counts all the same, and so does a library whose package is not known."""
        packages, needs = ds.packages_of(self.first / "target", dc.TRIPLE), {"one": {"workloads"}, "two": {"workloads"}}
        change = self.entry(self.flip(*self.LEFT)) / "relink"
        before, after = (ds.code_digests(r, ["one", "two"], packages, needs)[0] for r in (self.first / "relink", change))
        self.assertNotEqual(before["one"], after["one"])
        self.assertEqual(before["two"], after["two"])
        nobody = {k: v for k, v in packages.items() if v != "left"}
        before, after = (ds.code_digests(r, ["one", "two"], nobody, NEEDS)[0] for r in (self.first / "relink", change))
        self.assertNotEqual(before["two"], after["two"])

    def test_what_cannot_be_read_has_no_digest(self):
        for pattern, damage in ((self.MAIN, lambda d: d[:len(d) // 2]), (self.MAIN, lambda d: b"!" + d[1:]), ("*-libleft*.rlib", lambda d: d[:-100]), ("*-libleft*.rlib", lambda d: b"x" * 100)):
            relink = Path(tempfile.mkdtemp(dir=self.root)) / "relink"
            shutil.copytree(self.first / "relink", relink)
            f = self.file(relink, pattern)
            f.write_bytes(damage(f.read_bytes()))
            got, why = ds.code_digests(relink, ["one", "two"], ds.packages_of(self.first / "target", dc.TRIPLE), NEEDS)
            self.assertEqual(got, {"one": None, "two": None})
            self.assertEqual(set(why), {"one", "two"})
        got, why = ds.code_digests(self.first / "relink", ["one", "three"], ds.packages_of(self.first / "target", dc.TRIPLE), NEEDS)
        self.assertIsNone(got["three"])
        self.assertIsNotNone(got["one"])

    @unittest.skipUnless(dc.LLD.exists(), "needs lld")
    def test_the_linker_reaches_nothing_else(self):
        """Another opinion: lld with `work_one` as the only root and --gc-sections says which sections of the program it needs."""
        f = self.file(self.first / "relink", self.MAIN)
        elf = ds.Elf(f.read_bytes())
        for w in ("one", "two"):
            root, = {elf.symbol_name(n) for n in range(len(elf.symbols)) if f"work_{w}" in elf.symbol_name(n) and elf.symbols[n][1] >> 4 == 0} or {None}
            needed = sections_for(f, root, self.root)
            self.assertTrue(needed)
            before, _, mine = elf.reach(f"work_{w}")
            self.assertLessEqual(set(needed), mine)
            data = bytearray(f.read_bytes())
            for i in needed:
                _, kind, _, _, at, size, *_ = elf.sections[i]
                if kind != ds.NOBITS and size:
                    data[at + size // 2] ^= 1
                    self.assertNotEqual(ds.Elf(bytes(data)).reach(f"work_{w}")[0], before, elf.section_name(i))
                    data[at + size // 2] ^= 1


def sections_for(program, root, where):
    """The numbers of the sections with code and constants of an object file that lld keeps if only the local function `root` is needed.

    A linker takes only global symbols as a root, so the function is made global in a copy."""
    data, elf = bytearray(Path(program).read_bytes()), ds.Elf(Path(program).read_bytes())
    table = elf.sections[elf.symtab]
    n, = [i for i, s in enumerate(elf.symbols) if s[3] and elf.symbol_name(i) == root]
    # The symbol moves behind the local ones: the last local one takes its place, and every relocation that names one of the two is told.
    last = table[7] - 1
    a, b = table[4] + 24 * n, table[4] + 24 * last
    data[a:a + 24], data[b:b + 24] = data[b:b + 24], data[a:a + 24]
    data[b + 4] = 1 << 4 | data[b + 4] & 15
    swap = {n: last, last: n}
    for s in elf.sections:
        if s[1] == ds.RELA:
            for at in range(s[4], s[4] + s[5], 24):
                number = int.from_bytes(data[at + 12:at + 16], "little")
                data[at + 12:at + 16] = swap.get(number, number).to_bytes(4, "little")
    header = int.from_bytes(data[40:48], "little") + 64 * elf.symtab
    data[header + 44:header + 48] = last.to_bytes(4, "little")  # the first symbol that is not local
    with tempfile.TemporaryDirectory(dir=where) as d:
        copy = Path(d) / "copy.o"
        copy.write_bytes(data)
        r = subprocess.run([dc.LLD, "-flavor", "gnu", "-shared", "-Bsymbolic", "--unresolved-symbols=ignore-all", "-z", "notext", "-z", "nostart-stop-gc", "--gc-sections", "-u", root, f"--version-script={version(d, root)}",
                            "--print-gc-sections", "--icf=none", "-o", f"{d}/out", copy], capture_output=True, text=True)
        if r.returncode:
            raise AssertionError(r.stderr[-2000:])
        gone = collections.Counter(re.findall(r"removing unused section \S*copy\.o:\((.*)\)$", r.stdout, re.M))
    kept = {}
    for i, s in enumerate(elf.sections):
        name = elf.section_name(i)
        if s[2] & ds.ALLOC and name != ".eh_frame":
            if gone[name]:
                gone[name] -= 1
            else:
                kept[i] = name
    # lld keeps the tables for unwinding of all functions, needed or not (`scanEhFrameSection`). Only those of functions that it kept say something.
    code = {re.sub(r"^\.text\.(unlikely\.|hot\.)?", "", n) for n in kept.values() if n.startswith(".text.")}
    tables = {i for i, n in kept.items() if n.startswith(".gcc_except_table")}
    mine = {i for i in tables if kept[i].removeprefix(".gcc_except_table.") in code}
    return [i for i, n in kept.items() if i not in tables - mine and (mine or not n.endswith("DW.ref.rust_eh_personality"))]


def version(where, root):
    f = Path(where) / "version"
    f.write_text("{ global: %s; local: *; };\n" % root)
    return f


class Harness(Program):
    """Who is measured? With the real `Run`, a real Callgrind and a real clock."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        said = {w: subprocess.run([cls.first / "workloads", w], capture_output=True, text=True, check=True).stdout.split()[1] for w in ("one", "two")}
        cls.chosen = [dc.Workload(w, "train", "small", said[w]) for w in ("one", "two")]

    def setUp(self):
        self.where = tempfile.mkdtemp(dir=self.root)
        self.cache = Small(self.where, self.first)
        self.addCleanup(self.cache.close)
        self.patient = []
        for thing, name, new in ((dc, "closure", lambda split, names, needs: frozenset().union(*(NEEDS[n] for n in names))), (dev84.builds, "calm", lambda patience=0, **_: self.patient.append(patience) or 1.0),
                                 (dev84.builds, "pace", lambda *_: 1.0), (dc, "plain_key", lambda s, f: f"{s} {f}"), (dc, "sources_key", lambda s: s), (al, "quietest", lambda *_: max(os.sched_getaffinity(0)))):
            p = mock.patch.object(thing, name, new)
            p.start()
            self.addCleanup(p.stop)

    def go(self, arm, *more, clock=True):
        """(the results, who was counted anew, {workload: how often the clock ran its programs}). Without `clock` the programs are not run, only counted."""
        self.cache.the_arm, self.cache.asked, self.patient[:] = arm, [], []
        real, ran = al.Clock.both, collections.Counter()

        def both(me, program, key=0):
            ran[me.name] += key != 0  # 0 is `settle`
            return real(me, program, key) if clock else (1000, 1000)
        run = dev84.Run(self.cache, dev84.arguments(["--env", "X=1", *more]), self.chosen)
        with mock.patch.object(al.Clock, "both", both), open(os.devnull, "w") as null, contextlib.redirect_stdout(null):
            run.build(), run.count(), run.time()
        r = run.results()
        self.assertIn("| one | train |", dev84.markdown(r))
        return r, {(n, side) for n, side, how in self.cache.asked if how == "counted"}, dict(ran)

    def by(self, r):
        return {n: (w["count_by"], w["time_by"]) for n, w in r["workloads"].items()}

    def test_nobody_is_measured_if_nothing_changed(self):
        def notes(relink):  # so that the program is not the same byte by byte, but the code is
            f = self.file(relink, self.MAIN)
            data = f.read_bytes()
            elf = ds.Elf(data)
            _, _, _, _, at, size, *_ = next(s for i, s in enumerate(elf.sections) if elf.section_name(i) == ".comment")
            f.write_bytes(data[:at + 1] + b"#" + data[at + 2:])
        arm = self.entry(notes)
        self.assertNotEqual(self.cache.about(arm)["sha256"], self.cache.about(self.first)["sha256"])
        r, counted, ran = self.go(arm)
        self.assertEqual(self.by(r), dict.fromkeys(("one", "two"), ("unchanged_by_sha", "unchanged_by_sha")))
        self.assertEqual((counted, ran), ({("one", "old"), ("two", "old")}, {}))
        self.assertTrue(all(w["prev_ir"] == w["new_ir"] and w["time"]["ratio"] == 1.0 for w in r["workloads"].values()))
        self.assertEqual(r["selection"]["time"], {"measured": 0, "unchanged_by_sha": 2, "cached_by_sha": 0})
        self.assertIn("time: 0 measured, 2 unchanged_by_sha, 0 cached_by_sha", "\n".join(dev84.selected(r)))

    def test_one_bit_forces_callgrind_and_the_clock(self):
        """In code, in a constant and in a library. Each of these bits makes the result wrong, and that has to be found."""
        for what, place, hit, other in (("text", self.TEXT, "one", "two"), ("rodata", self.TABLE, "one", "two"), ("rlib", self.LEFT, "one", "two"), ("the other rlib", self.RIGHT, "two", "one")):
            with self.subTest(what):
                r, counted, ran = self.go(self.entry(self.flip(*place)))
                self.assertEqual(self.by(r), {hit: ("measured", "measured"), other: ("unchanged_by_sha", "unchanged_by_sha")})
                self.assertIn((hit, "new"), counted)
                self.assertNotIn((other, "new"), counted)
                self.assertGreater(ran[hit], 0)
                self.assertNotIn(other, ran)
                self.assertFalse(r["workloads"][hit]["same_result"])
                self.assertEqual(len([x for x in r["wrong"] if x.startswith(f"{hit}: ")]), 2, "Callgrind and the clock both have to see it")

    def slower(self, turns):
        """`g` with some instructions more that change nothing. The library is compiled for it, as another plugin would do."""
        def change(relink):
            d = Path(tempfile.mkdtemp(dir=self.root))
            (d / "lib.rs").write_text(FILES["right/src/lib.rs"].replace("{ a.", "{ for i in 0..%d { std::hint::black_box(i); } a." % turns))
            subprocess.run(["rustc", "--crate-type=lib", "--crate-name=right", "-Copt-level=3", "-Ccodegen-units=1", "--emit=obj", "-o", d / "g.o", d / "lib.rs"], check=True, capture_output=True)
            f = self.file(relink, "*-libright*.rlib")
            old = next(n for n, _ in ds.library(f).objects)
            elf, new = ds.Elf(dict(ds.members(f.read_bytes()))[old]), ds.Elf((d / "g.o").read_bytes())
            wanted, = (n for n in elf.globals[0] if "right" in n and n.endswith("g") or "5right1g" in n)
            mine, = (n for n in new.globals[0] if "5right1g" in n)
            subprocess.run(["objcopy", f"--redefine-sym={mine}={wanted}", d / "g.o", d / old], check=True)
            subprocess.run(["ar", "r", f, d / old], check=True, capture_output=True)
        return change

    def test_a_measured_arm_is_measured_once(self):
        a, b = self.entry(self.slower(40)), self.entry(self.slower(41))
        first, _, ran = self.go(a)
        self.assertEqual(first["wrong"], [])
        self.assertEqual(self.by(first), {"one": ("unchanged_by_sha", "unchanged_by_sha"), "two": ("measured", "measured")})
        self.assertGreater(first["workloads"]["two"]["time"]["ratio"], 1.2)
        self.assertGreater(first["workloads"]["two"]["new_ir"], 1.2 * first["workloads"]["two"]["prev_ir"])
        self.assertGreaterEqual(ran["two"], 2 * dt.LEAST * dt.FIRST)
        # the same code in another program
        again, counted, ran = self.go(self.entry(self.slower(40), self.flip(*self.LEFT)))
        self.assertEqual(self.by(again), {"one": ("measured", "measured"), "two": ("cached_by_sha", "cached_by_sha")})
        self.assertNotIn(("two", "new"), counted)
        self.assertNotIn("two", ran)
        for k in ("prev_ir", "new_ir"):
            self.assertEqual(again["workloads"]["two"][k], first["workloads"]["two"][k])
        self.assertEqual(again["workloads"]["two"]["time"], {**first["workloads"]["two"]["time"], "cached": True})
        self.assertIn("(cached)", dev84.markdown(again))
        # one instruction more
        other, counted, ran = self.go(b)
        self.assertEqual(self.by(other)["two"], ("measured", "measured"))
        self.assertIn(("two", "new"), counted)
        self.assertGreater(ran["two"], 0)

    def test_three_orders_of_three_rounds_are_enough_if_all_agree(self):
        """A clock without noise: 18 programs for a workload, and not a single one more."""
        ran = collections.Counter()

        def both(clock, program, key=0):
            ran[clock.name] += key != 0
            return (1000, 1000 if "old-" in str(program) else 900)
        arm, real = self.entry(self.slower(40)), al.Clock.both
        with mock.patch.object(al.Clock, "both", both):
            self.assertIsNot(al.Clock.both, real)
            self.cache.the_arm = arm
            run = dev84.Run(self.cache, dev84.arguments(["--env", "X=1"]), self.chosen)
            with open(os.devnull, "w") as null, contextlib.redirect_stdout(null):
                run.build(), run.time()
        self.assertEqual(dict(ran), {"two": 18})
        self.assertEqual(run.rows["two"]["time"]["adaptive"], {"orders": 3, "rounds": [3, 3, 3], "why": "narrow"})

    def test_a_damaged_note_is_not_used(self):
        a = self.entry(self.slower(3))
        self.go(a)
        notes = [f for kind in ("times", "counts") for f in (Path(self.where) / kind).glob("*.json")]
        self.assertEqual(len(notes), 2)
        for f in notes:
            said = json.loads(f.read_text())
            said["row"]["ratio" if f.parent.name == "times" else "ir"] = 7
            f.write_text(json.dumps(said))
        for f in Path(self.where).glob("callgrind/*/*/two.json"):
            f.unlink()
        r, _, ran = self.go(a)
        self.assertEqual(self.by(r)["two"], ("measured", "measured"))
        self.assertNotEqual(r["workloads"]["two"]["time"]["ratio"], 7)
        self.assertGreater(ran["two"], 0)

    def test_force_all_measures_everybody_in_full(self):
        arm = self.entry(self.slower(3))
        self.go(arm)
        made = len(self.cache.made)
        with mock.patch.object(dt, "compare_dev", side_effect=AssertionError("stops early")), mock.patch.object(self.cache, "recall", side_effect=AssertionError("looks something up")):
            r, counted, ran = self.go(arm, "--force-all")
        self.assertEqual(self.by(r), dict.fromkeys(("one", "two"), ("measured", "measured")))
        self.assertEqual(counted, {(w, side) for w in ("one", "two") for side in ("old", "new")})
        self.assertEqual(self.cache.made[made:], [True, True], "both flavours are built anew")
        self.assertEqual(ran, dict.fromkeys(("one", "two"), 2 * 6 * 5))
        self.assertEqual([(w["time"]["orders"], w["time"]["rounds"]) for w in r["workloads"].values()], [(6, 5)] * 2)
        self.assertEqual(self.patient, [600], "it waits for a quiet machine")
        self.assertIn("nothing may be left out", "\n".join(dev84.selected(r)))
        # and what it found takes the place of the quick result
        after, _, ran = self.go(arm)
        self.assertEqual(self.by(after)["two"], ("cached_by_sha", "cached_by_sha"))
        self.assertEqual(after["workloads"]["two"]["time"], {**r["workloads"]["two"]["time"], "cached": True})
        self.assertEqual(ran, {})

    def test_final_measures_everybody_in_full(self):
        """Also if the program is the same to the last bit."""
        with mock.patch.object(dt, "compare_dev", side_effect=AssertionError("stops early")), mock.patch.object(self.cache, "recall", side_effect=AssertionError("looks something up")):
            r, counted, ran = self.go(self.entry(), "--mode", "final", clock=False)  # 672 programs
        self.assertEqual(self.by(r), dict.fromkeys(("one", "two"), ("measured", "measured")))
        self.assertEqual(counted, {(w, side) for w in ("one", "two") for side in ("old", "new")})
        self.assertEqual(ran, dict.fromkeys(("one", "two"), 2 * 24 * 7))
        self.assertEqual({(w["time"]["orders"], w["time"]["rounds"]) for w in r["workloads"].values()}, {(24, 7)})
        self.assertEqual((self.patient, r["machine"]["cpu"]), ([600], 0))
        self.assertEqual(self.cache.made, [True, True])


class Timer(unittest.TestCase):
    def test_when_it_stops(self):
        self.assertIsNone(dt.verdict([1.0, 1.0]), "two orders are never enough")
        self.assertEqual(dt.verdict([1.0, 1.001, 0.999]), "narrow")
        self.assertEqual(dt.verdict([0.80, 0.81, 0.79]), "clear")
        self.assertEqual(dt.verdict([1.0, 1.0065, 0.9935]), "neutral")
        self.assertIsNone(dt.verdict([1.006, 1.0125, 0.9995]), "too far from 1 to be called neutral")
        self.assertIsNone(dt.verdict([0.95, 1.0, 1.05]))
        self.assertIsNone(dt.verdict([0.97, 0.98, 0.985]), "3% off, but the interval reaches to 1.5%")

    def rounds(self, noise):
        asked = collections.Counter()

        def run(program, key):
            asked[key[0]] += 1
            return 1e6 * (1 + noise * (key[1] % 2))
        r = dt.compare_dev({"old": lambda s: "old", "new": lambda s: "new"}, run)
        return r, asked

    def test_more_rounds_if_the_runs_do_not_agree(self):
        for noise, rounds in ((0.0, 3), (0.03, 3), (0.05, 5)):
            r, asked = self.rounds(noise)
            self.assertEqual(r["adaptive"], {"orders": 3, "rounds": [rounds] * 3, "why": "narrow"})
            self.assertEqual(set(asked.values()), {2 * rounds})

    @staticmethod
    def simulated(compare, factor, order, run, seed, **clock):
        """`order`: what the order of the functions does to a program. `run`: what differs from one process to the next, always slower and never faster."""
        rng, processes = random.Random(seed), [0]

        def once(program, key):
            processes[0] += 1
            return program * (1 + abs(rng.gauss(0, run)) + (0.05 if rng.random() < 0.03 else 0))
        r = compare({"old": lambda s: 1e6 * rng.gauss(1, order), "new": lambda s: 1e6 * factor * rng.gauss(1, order)}, once, **clock)
        return r, processes[0]

    def test_how_often_it_is_wrong(self):
        """400 workloads each. The old rule takes 40 processes at least."""
        n, dev = 400, dev84.CLOCK["dev"]
        for order in (0.002, 0.006, 0.015):
            rows = [self.simulated(dt.compare_dev, 1.0, order, 0.006, s) for s in range(n)]
            wrong = sum(r["clear"] for r, _ in rows) / n
            far = sum(abs(r["ratio"] - 1) - r["half_width"] > 0.015 for r, _ in rows) / n
            self.assertLess(wrong, 0.12, f"no difference, but called one, at {order}")
            self.assertLess(far, 0.02, "no difference, but called more than 1.5%")
            missed = sum(not r["clear"] or r["ratio"] > 1 for r, _ in (self.simulated(dt.compare_dev, 0.9, order, 0.006, s) for s in range(n))) / n
            self.assertLess(missed, 0.05 if order < 0.01 else 0.25, "10% faster, and not seen")
            used, before = (statistics.fmean(p for _, p in x) for x in (rows, [self.simulated(dev84.compare, 1.0, order, 0.006, s, **dev) for s in range(n)]))
            self.assertLess(used, 0.75 * before)


class Seeds(unittest.TestCase):
    """What the next arm starts from. The arms are folders with a few words in them."""

    PLANS = [{"plain": {"*": "all", "left": "a", "right": "b"}, "ids": {"*": "all", "left": "a1", "right": "b1"}}]

    def setUp(self):
        self.temporary = folder()
        self.addCleanup(self.temporary.cleanup)
        self.cache = dc.Cache(Path(self.temporary.name) / "cache")
        self.addCleanup(self.cache.close)

    def arm(self, name, base="base", plans=PLANS, age=0):
        d = self.cache.root / f"arms/train/count-{name}"
        library = d / "target" / dc.TRIPLE / "release/build/left/0/out/libleft-0.rlib"
        library.parent.mkdir(parents=True)
        library.write_text(name), (d / "workloads").write_text(name)
        (d / ".ready").write_text(json.dumps({"sha256": dc.sha256(d / "workloads")}))
        (d / "seed.json").write_text(json.dumps({"base": base, "plans": plans, "files": self.cache._compiled(d / "target")}))
        os.utime(d / "seed.json", (time.time() - age,) * 2)
        return d

    def seed(self, base="base", plans=PLANS, only=None):
        with self.cache.seed("train", "count", base, plans, only) as (d, changed):
            return d and d.name, changed

    @staticmethod
    def plans(**more):
        return [{k: {**Seeds.PLANS[0][k], **more} for k in ("plain", "ids")}]

    def test_the_packages_with_another_plan(self):
        self.arm("a")
        self.assertEqual(self.seed(), ("count-a", set()))
        self.assertEqual(self.seed(plans=self.plans(right="other")), ("count-a", {"right"}))
        self.assertEqual(self.seed(plans=self.plans(new="x")), ("count-a", {"new"}))
        self.assertEqual(self.seed(plans=self.plans(right="other", left="other"), only={"left"}), ("count-a", {"left"}), "the others never see the plugin")

    def test_everything_is_built_if_that_is_not_certain(self):
        nothing = (None, None)
        self.assertEqual(self.seed(), nothing, "there is no arm")
        self.arm("a")
        self.assertEqual(self.seed(base="another plugin, rustc, flag or variable"), nothing)
        self.assertEqual(self.seed(plans=self.plans(**{"*": "other"})), nothing, "something for all packages")
        self.assertEqual(self.seed(plans=[None]), nothing, "a plan that nobody can sort")
        self.assertEqual(self.seed(plans=[*self.PLANS, *self.PLANS]), nothing, "another number of plugins")

    def test_a_damaged_arm_is_no_seed(self):
        for name, part in (("a", "workloads"), ("b", f"target/{dc.TRIPLE}/release/build/left/0/out/libleft-0.rlib")):
            d = self.arm(name)
            self.assertEqual(self.seed(), (f"count-{name}", set()))
            (d / part).write_text("damaged")
            self.assertEqual(self.seed(), (None, None))
            shutil.rmtree(d)
        d = self.arm("c")
        (d / f"target/{dc.TRIPLE}/release/build/left/0/out/libmore-0.rlib").write_text("more")
        self.assertEqual(self.seed(), (None, None))

    def test_the_arm_with_the_least_to_do(self):
        self.arm("far", plans=self.plans(right="other", left="other")), self.arm("near", plans=self.plans(right="other"), age=100)
        self.assertEqual(self.seed(), ("count-near", {"right"}))

    def test_a_quick_look_does_not_take_the_seed_away(self):
        """Five arms from old to new, `p` is one that was made with --only. Cargo's folder stays with the newest of each kind, and with one in use."""
        for i, kind in enumerate("wwppp"):
            d = self.arm(f"{i}{kind}")
            (d / "seed.json").write_text(json.dumps({**json.loads((d / "seed.json").read_text()), "part": kind == "p"}))
            os.utime(d / ".ready", (1000 + i,) * 2)
        with dc.Cache(self.cache.root) as other:
            other.entry("arms/train/count-2p", None)
            self.assertEqual(self.cache.prune(), [])
            self.assertEqual({d.parent.name for d in self.cache.root.glob("arms/train/*/target")}, {"count-1w", "count-2p", "count-4p"})
        self.assertEqual({d.parent.name for d in self.cache.root.glob("arms/train/*/workloads")}, {"count-0w", "count-1w", "count-2p", "count-3p", "count-4p"}, "the programs all stay")

    def test_the_ids_count_if_they_are_in_the_program(self):
        self.arm("a")
        plans = [{"plain": self.PLANS[0]["plain"], "ids": {**self.PLANS[0]["ids"], "left": "a2"}}]
        self.assertEqual(self.seed(plans=plans), ("count-a", set()))
        (self.cache.root / "arms/train/count-a/plan0.json").write_text("{}")
        from evis_opt import plan_schema
        with mock.patch.object(plan_schema, "read_plan", lambda p: {}), mock.patch.object(ds, "ids_show", lambda plan, program: True):
            self.assertEqual(self.seed(plans=plans), ("count-a", {"left"}))

    def test_what_the_base_is_made_of(self):
        with folder() as d, mock.patch.object(dc, "plain_key", lambda s, f: f"{s} {f}"):
            so = Path(d) / "libevis.so"

            def base(text="code", extract="E", lower="L", **more):
                so.write_text(text), Path(f"{so}.extract_key").write_text(extract), Path(f"{so}.lower_key").write_text(lower)
                return dc.arm_base("train", "count", dc.Arm((str(so),), ("plan.json",), **more))
            before = base()
            self.assertEqual(base(), before)
            for other in ({"text": "other"}, {"extract": "E2"}, {"lower": "L2"}, {"flags": ("-Copt-level=2",)}, {"env": (("X", "1"),)}, {"only": frozenset(["hex"])}):
                self.assertNotEqual(base(**other), before, other)

    def test_a_fresh_arm_has_no_seed(self):
        for differs in (False, True):
            with self.subTest(differs=differs):
                self.fresh(differs)
                shutil.rmtree(self.cache.root)
                self.cache.close()

    def fresh(self, differs):
        """`make` of an arm without Cargo: what does it start from?"""
        plain = self.cache.root / "plain-entry"
        (plain / "relink").mkdir(parents=True)
        for fresh, seeds in ((False, 1), (True, 0)):
            asked, started = [], []

            @contextlib.contextmanager
            def seed(*_):
                asked.append(1)
                yield None, None

            def start(origin, target, rebuild):
                started.append((origin, rebuild))
                target.mkdir()
                return 0.0
            with mock.patch.multiple(self.cache, plain=lambda *_: plain, sources=lambda s: plain, tools=lambda: plain, seed=seed, _finish=lambda part, *a, **k: (part / "workloads").write_text("other" if fresh and differs else "x") and {"sha256": dc.sha256(part / "workloads")},
                                     _after=lambda *a, **k: []), mock.patch.multiple(dc, seed_cargo_target=start, cargo=lambda *a, **k: ("", 0.0), plain_key=lambda s, f: f"{s} {f}"):
                self.cache.arm("train", "count", dc.Arm(flags=("-Cx",)), fresh=fresh)
            self.assertEqual((len(asked), started), (seeds, [(plain / "target", None)]), "all packages, from the plain program")
        made = sorted((self.cache.root / "arms/train").iterdir(), key=lambda d: (d / ".ready").stat().st_mtime_ns)
        self.assertEqual(len({len(d.name) for d in made}), 1, "the length of the path moves the stack")
        self.assertEqual(len(made), 2, "a fresh one does not take the place of the one that is there")
        self.assertEqual([self.cache.about(d)["differs"] for d in made], [False, differs], "is the quick program the same as the full one?")

    def test_a_quick_program_that_is_not_the_full_one_is_reported(self):
        entry, plain = Path(self.temporary.name) / "new", Path(self.temporary.name) / "old"
        entry.mkdir()
        for differs in (False, True):
            (entry / ".ready").write_text(json.dumps({"rebuilt": ["workloads"], "seed": "plain", "build_seconds": 1.0, "differs": differs}))
            cache = mock.Mock(log=[("new", "made", 1.0)], root=entry.parent, said_by_plugins=lambda e: {}, about=lambda e: json.loads((e / ".ready").read_text()), plain=lambda *a: plain, arm=lambda *a: entry)
            run = dev84.Run(cache, dev84.arguments(["--force-all", "--steps", "count"]), [dc.catalog()["hex"]])
            run.arm = lambda split: dc.Arm()
            with open(os.devnull, "w") as null, contextlib.redirect_stdout(null):
                run.build()
            self.assertEqual(len(run.wrong), differs)


class Plans(unittest.TestCase):
    """Which package is an entry of a plan about?"""

    MODULES = {"left.1-cgu.0": "left", "right.1-cgu.0": "right", "workloads.1-cgu.0": "workloads"}
    FUNCTIONS = {"f": ["left.1-cgu.0"], "g": ["right.1-cgu.0"], "both": ["left.1-cgu.0", "right.1-cgu.0"]}

    def packages(self, *entries, ids=False):
        from evis_opt import plan_schema
        plan = {**{s: [] for s in plan_schema.SECTIONS}, "schema": "s", "version": 1, "arbiter": {}, "digests": {"vec_source": "v", "seq_kernels": "k"}}
        for section, e in entries:
            plan[section] = [*plan[section], e]
        with mock.patch.object(plan_schema, "entries_of", lambda p: [(s, i, e) for s in plan_schema.SECTIONS for i, e in enumerate(p[s])]):
            return ds.plan_packages(plan, self.FUNCTIONS, self.MODULES, ids)

    def low(self, function, **more):
        return "stage2_lowering", {"id": "low_0001", "function": function, "kernel": "crc", **more}

    def slp(self, function, sha="abc"):
        return "stage3_anti_slp", {"id": "slp_0001", "function": function, "ir_sha256": sha}

    def moved(self, a, b, ids=False):
        return ds.moved([self.packages(*a, ids=ids)], [self.packages(*b, ids=ids)])

    def test_who_is_compiled_again(self):
        f, g = self.low("f"), self.low("g")
        self.assertEqual(self.moved([f, g], [f, g]), set())
        self.assertEqual(self.moved([f, g], [f]), {"right"})
        self.assertEqual(self.moved([f, g], [f, self.low("g", kernel="other")]), {"right"})
        self.assertEqual(self.moved([f, g, self.low("both")], [f, g]), {"left", "right"}, "an inline function is in both")
        self.assertEqual(self.moved([f, g], [f, self.low("g", id="low_0002")]), set(), "only a number")
        self.assertEqual(self.moved([f, g], [f, self.low("g", id="low_0002")], ids=True), {"right"})
        self.assertEqual(self.moved([("stage1_hints", {"id": "h", "module": "left.1-cgu.0", "function": "f", "n": 1})], [("stage1_hints", {"id": "h", "module": "left.1-cgu.0", "function": "f", "n": 2})]), {"left"})

    def test_when_all_packages_are(self):
        f, g = self.low("f"), self.low("g")
        self.assertIsNone(self.moved([f, g], [f, g, self.low("nobody knows it")]))
        self.assertIsNone(self.moved([f], []), "the plugin leaves out a whole pass if a section is empty")
        self.assertIsNone(self.moved([f, self.slp("f")], [f, self.slp("f"), self.slp("g", "")]), "without a hash it is good for any function of that name")
        self.assertEqual(self.moved([f, self.slp("f")], [f, self.slp("f"), self.slp("g")]), {"right"})


class Planning(unittest.TestCase):
    """Which plans are made, by whom, with how many workers, and out of what. The planner is a few lines that write down what they saw."""

    PLANNER = """
import json, os, pathlib, sys, time
contracts, survey, plan, workers, split, flavour, log = sys.argv[1:]
start = time.time()
seen = sorted({json.loads(x)["metadata"]["function"] for f in pathlib.Path(contracts).glob("*.jsonl") for x in f.read_text().splitlines() if "metadata" in x})
time.sleep(0.25)
pathlib.Path(plan).write_text(json.dumps(seen))
print("saw", len(seen))
with open(log, "a") as f:
    f.write(json.dumps([start, time.time(), split, flavour, int(workers), os.environ["EVIS_WORKERS"], os.environ["PARE_JOBS"], seen]) + "\\n")
"""
    # function -> modules. `both` is in a package that counts and in one that does not, and nobody knows the package of `m.new`
    FUNCTIONS = {"of_base32": ["m.base32"], "of_main": ["m.workloads"], "of_hex": ["m.hex"], "both": ["m.base32", "m.hex"], "of_new": ["m.new"]}
    MODULES = {"m.base32": "base32", "m.hex": "hex", "m.workloads": "workloads"}
    MINE = ["both", "of_base32", "of_main", "of_new"]

    def setUp(self):
        self.temporary = folder()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "planner.py").write_text(self.PLANNER)
        (self.root / "libevis.so").write_text("plugin")
        command = "{python} -B %s {contracts} {survey} {plan} {workers} {split} {flavour} %s" % (self.root / "planner.py", self.root / "log")
        self.surveys = {}
        for s in dc.SPLITS:
            for flavour in ("count", "wall64"):
                contracts, survey = (self.root / f"{s}-{flavour}-{k}" for k in ("contracts", "survey"))
                self.write(contracts, survey, f"{s} {flavour}")
                self.surveys[s, flavour] = contracts, survey
        key = lambda command, contracts, survey, plugin, origin=None: dc.digest("plan", command, dc.contents(contracts), dc.contents(survey))  # noqa: E731
        for thing, name, value in ((dev84, "PLANNERS", {"libevis": command}), (dev84, "OUT", self.root / "out"), (dc, "plan_key", key), (dc, "closure", lambda split, names, needs: frozenset(["workloads", *names]))):
            p = mock.patch.object(thing, name, value)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.dict(os.environ)
        p.start()
        self.addCleanup(p.stop)
        for k in ("EVIS_NO_PROOF_CACHE", "EVIS_FRESH", "EVIS_FRESH_PROOFS"):
            os.environ.pop(k, None)

    def write(self, contracts, survey, what):
        contracts.mkdir()
        for m in ("m.base32", "m.hex", "m.workloads", "m.new"):
            mine = [n for n, where in self.FUNCTIONS.items() if m in where]
            rows = [{"kind": "loop", "metadata": {"module": m, "function": n}, "what": what} for n in mine] + [{"schema": "summary", "module": m}]
            (contracts / f"{m}.jsonl").write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows))
            for part, more in (("seq", {"holes": dict.fromkeys(mine, 1), "tables": {"T": "00"}}), ("vec", {"loops": [{"function": n, "turn": f"t-{n}"} for n in mine], "turns": {f"t-{n}": {} for n in mine}})):
                (survey / part).mkdir(parents=True, exist_ok=True)
                (survey / part / f"{m}.json").write_text(json.dumps({"module": m, "functions": {n: f"ir of {n} in {m}" for n in mine}, **more}))
            (survey / "vec" / f"{m}.ll").write_text(f"; {m}")
        (survey / "pixel.jsonl").write_text("".join(json.dumps({"function": n, "module": m}) + "\n" for n, where in self.FUNCTIONS.items() for m in where))

    def go(self, *argv):
        """(the Run after its step `plan`, what the planner wrote down this time)"""
        a = dev84.arguments(["--plugin", str(self.root / "libevis.so"), "--steps", "plan,build,count,time", *argv])
        chosen = dev84.choose(a.splits.split(","), [x for x in a.only.split(",") if x], a.profile)
        (self.root / "log").unlink(missing_ok=True)
        with dc.Cache(self.root / "cache") as c, mock.patch.multiple(c, dependencies=lambda split: {}, modules=lambda split, flavour: self.MODULES):
            run = dev84.Run(c, a, chosen)
            run.surveys = {(s, f): (self.surveys[s, f][0], {p: self.surveys[s, f][1] for p in run.plugins}) for f in run.flavours for s in run.splits}
            run.plan()
        rows = [json.loads(x) for x in (self.root / "log").read_text().splitlines()] if (self.root / "log").exists() else []
        return run, sorted(rows)

    def test_the_shares(self):
        self.assertEqual([dev84.shares(n, w) for n, w in ((1, 1), (6, 1), (6, 2), (6, 3), (6, 4), (3, 6), (2, 6), (1, 6), (2, 5))], [[1], [1], [2], [3], [2, 2], [2, 2, 2], [3, 3], [6], [3, 2]])
        for n in range(1, 8):
            for w in range(1, 13):
                got = dev84.shares(n, w)
                self.assertEqual(sum(got), w)
                self.assertTrue(1 <= len(got) <= n and min(got) >= 1)

    def test_only_missing_plans_get_workers(self):
        """Six plans. Three are there already, and the other three share four workers, the split that takes longest first."""
        self.go("--splits", "val2", "--workers", "2")
        self.go("--splits", "train", "--steps", "plan,count", "--workers", "2")
        run, rows = self.go("--workers", "4")
        self.assertEqual({(s, f) for _, _, s, f, *_ in rows}, {("train", "wall64"), ("val", "count"), ("val", "wall64")})
        self.assertLessEqual({(n, a, b) for *_, n, a, b, _ in rows}, {(2, "2", "2"), (4, "4", "4")}, "one worker each if known plans had a share; trailing plan claims freed workers")
        self.assertEqual(rows[0][2:4] if rows[0][2] == "train" else rows[1][2:4], ["train", "wall64"], "it is among the first two")
        for at, *_ in rows:
            self.assertLessEqual(sum(n for a, b, _, _, n, *_ in rows if a <= at < b), 4)
        self.assertEqual(sum("(known)" in x for x in run.notes), 3)
        self.assertEqual(self.go("--workers", "4")[1], [], "now all are known")

    def test_the_longest_first(self):
        """The order comes from `dev84.PLANNING`, and splits that take equally long keep the order of `SPLITS`."""
        self.assertEqual(set(dev84.PLANNING), set(dc.SPLITS))
        order = sorted(dc.SPLITS, key=dev84.PLANNING.get, reverse=True)
        _, rows = self.go("--workers", "1")
        self.assertEqual([s for _, _, s, *_ in rows], [s for s in order for _ in range(2)], "the two builds of a split one after the other")
        self.assertTrue(all(b[0] >= a[1] for a, b in zip(rows, rows[1:])), "one worker, one planner")

    def test_a_part_is_planned_from_its_packages(self):
        run, rows = self.go("--only", "base32", "--workers", "2")
        self.assertEqual([r[-1] for r in rows], [self.MINE] * 2)
        self.assertIn("for 2 packages", run.notes[0])
        self.assertEqual(self.go("--only", "base32", "--workers", "2")[1], [], "it is kept")
        self.assertEqual(len(self.go("--only", "adler2", "--workers", "2")[1]), 2, "another part is another plan")
        self.assertEqual([r[-1] for r in self.go("--only", "base32", "--all-crates")[1]], [sorted(self.FUNCTIONS)] * 2, "all packages get the plugin, so all are planned")

    def test_a_part_never_passes_for_the_whole(self):
        part, _ = self.go("--only", "base32")
        whole, rows = self.go("--splits", "train")
        self.assertEqual([r[-1] for r in rows], [sorted(self.FUNCTIONS)] * 2, "the planner is asked, and sees everything")
        a, b = (Path(r.plans[0].replace("{split}", "train").replace("{flavour}", "count")) for r in (part, whole))
        self.assertEqual((json.loads(a.read_text()), json.loads(b.read_text())), (self.MINE, sorted(self.FUNCTIONS)), "neither lies where the other one is looked for")
        # Now the other way round: a plan for everything is good for a part, and nobody plans.
        again, rows = self.go("--only", "base32")
        self.assertEqual((rows, json.loads(a.read_text())), ([], sorted(self.FUNCTIONS)))
        self.assertEqual(again.plans, part.plans)

    def test_a_part_under_the_key_of_the_whole_is_refused(self):
        """What no run does: the entry of a part lies where that of the whole split belongs."""
        self.go("--only", "base32")
        plans = self.root / "cache/plans"
        part, = [d for d in plans.iterdir() if json.loads((d / "plan.json").read_text()) == self.MINE and "count" in self.flavour_of(d)]
        contracts, survey = self.surveys["train", "count"]
        key = dc.plan_key(dev84.PLANNERS["libevis"], contracts, survey, None)
        self.assertEqual(part.name, dc.part_key(key, ["workloads", "base32"]))
        shutil.copytree(part, plans / key)
        with dc.Cache(self.root / "cache") as c:
            self.assertFalse(c.has_plan(key))
            self.assertTrue(c.has_plan(part.name, {"base32", "workloads"}))
        _, rows = self.go("--splits", "train")
        self.assertEqual([r[-1] for r in rows], [sorted(self.FUNCTIONS)] * 2)
        self.assertIsNone(json.loads((plans / key / ".ready").read_text())["only"])

    def flavour_of(self, entry):
        """Which of the two flavours of Train an entry was made for"""
        return [f for f in ("count", "wall64") if entry.name == dc.part_key(dc.plan_key(dev84.PLANNERS["libevis"], *self.surveys["train", f], None), ["base32", "workloads"])]

    def test_the_key_of_a_part(self):
        self.assertEqual(dc.part_key("k", ["a", "b"]), dc.part_key("k", {"b", "a"}))
        self.assertEqual(len({"k", dc.part_key("k", ["a"]), dc.part_key("k", ["b"]), dc.part_key("k", ["a", "b"]), dc.part_key("l", ["a"])}), 5)

    def test_what_a_planner_sees_of_a_part(self):
        """All rows about a function that counts, in every module, and nothing about others: neither in the contracts nor in the survey."""
        contracts, survey = dc.part_of_survey(*self.surveys["train", "count"], self.MODULES, {"base32", "workloads"}, self.root / "part")
        rows = [json.loads(x) for f in sorted(contracts.iterdir()) for x in f.read_text().splitlines()]
        self.assertEqual({(r["metadata"]["function"], r["metadata"]["module"]) for r in rows if "metadata" in r}, {(n, m) for n in self.MINE for m in self.FUNCTIONS[n]})
        self.assertEqual(sum(r.get("schema") == "summary" for r in rows), 4, "without its last line a file counts as damaged")
        hexes = {part: json.loads((survey / part / "m.hex.json").read_text()) for part in ("seq", "vec")}
        for m in hexes.values():
            self.assertEqual(m["functions"], {"both": "ir of both in m.hex"}, "a second fingerprint of the same function has to stay visible")
        self.assertEqual((hexes["seq"]["holes"], hexes["seq"]["tables"]), ({"both": 1}, {"T": "00"}))
        self.assertEqual((hexes["vec"]["loops"], hexes["vec"]["turns"]), ([{"function": "both", "turn": "t-both"}], {"t-both": {}}))
        self.assertEqual({(r["function"], r["module"]) for r in map(json.loads, (survey / "pixel.jsonl").read_text().splitlines())}, {(n, m) for n in self.MINE for m in self.FUNCTIONS[n]})
        self.assertEqual(sorted(f.relative_to(survey) for f in survey.rglob("*.ll")), sorted(f.relative_to(self.surveys["train", "count"][1]) for f in self.surveys["train", "count"][1].rglob("*.ll")))
        everything = dc.part_of_survey(*self.surveys["train", "count"], self.MODULES, set(self.MODULES.values()), self.root / "all")
        for copy, original in zip(everything, self.surveys["train", "count"]):
            self.assertEqual({str(f.relative_to(copy)): f.read_text() for f in copy.rglob("*") if f.is_file()}, {str(f.relative_to(original)): f.read_text() for f in original.rglob("*") if f.is_file()})

    def test_quick_looks_do_not_push_out_the_plans_of_whole_splits(self):
        with dc.Cache(self.root / "cache") as c:
            for i in range(6):
                c.planned(f"k{i}", lambda d: (d / "plan.json").write_text("[]") and None, ["hex"] if i % 2 else None)
                os.utime(self.root / f"cache/plans/k{i}/.ready", (i + 1,) * 2)
        with dc.Cache(self.root / "cache") as c:
            self.assertEqual(sorted(c.prune(plans=2)), ["plans/k0", "plans/k1"])


class Compilers(unittest.TestCase):
    def test_never_more_than_there_are_tokens(self):
        """Nine threads that each take the byte for a Cargo."""
        for n in (1, 2, 6):
            now, most, lock = [0], [0], threading.Lock()

            def compiler():
                with lock:
                    now[0] += 1
                    most[0] = max(most[0], now[0])
                time.sleep(0.002)
                with lock:
                    now[0] -= 1
            with ds.Tokens(n) as pool:
                def job():
                    with pool.one():
                        for _ in range(8):
                            compiler()
                threads = [threading.Thread(target=job) for _ in range(9)]
                [t.start() for t in threads], [t.join(30) for t in threads]
                os.set_blocking(pool.read, False)
                self.assertEqual(len(os.read(pool.read, 99)), n, "all bytes are back")
            self.assertLessEqual(most[0], n)

    def test_cargo_takes_part(self):
        """Three real Cargos with two tokens, and a rustc that writes down when it runs."""
        with folder() as d:
            d = Path(d)
            tools, log = d / "tools", d / "log"
            tools.mkdir()
            (tools / "wrap.sh").write_text(f'#!/bin/bash\nif [[ " $* " == *" --emit="*" --target "* ]]; then echo "+ $(date +%s%N)" >> {log}; sleep 0.15; "$@"; r=$?; echo "- $(date +%s%N)" >> {log}; exit $r; fi\nexec "$@"\n')
            (tools / "keep_link.sh").write_text('#!/bin/bash\nexec cc "$@"\n')
            for f in tools.iterdir():
                f.chmod(0o755)
            for name, text in FILES.items():
                f = d / "package" / name
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(text)
            subprocess.run(["cargo", "generate-lockfile", "--offline"], cwd=d / "package", check=True, capture_output=True)
            with ds.Tokens(2) as pool:
                threads = [threading.Thread(target=dc.cargo, args=(d / "package", d / f"target{i}", tools, dc.FLAVOURS["wall64"]), kwargs={"pool": pool}) for i in range(3)]
                [t.start() for t in threads], [t.join(120) for t in threads]
            now = most = 0
            rows = sorted((int(x.split()[1]), x[0]) for x in log.read_text().splitlines())
            for _, what in rows:
                now += 1 if what == "+" else -1
                most = max(most, now)
            self.assertEqual(len(rows), 2 * 3 * 3, "three Cargos with three crates each")
            self.assertEqual(most, 2)

    def test_more_workers_than_allowed(self):
        """--workers 40 does not get 40 compilers."""
        seen = []
        cache = mock.Mock(log=[], root=Path("/x"), said_by_plugins=lambda e: {})
        cache.plain = cache.arm = lambda *a, **k: seen.append(next(x.n for x in a if isinstance(x, ds.Tokens))) or Path("/x/y")
        run = dev84.Run(cache, dev84.arguments(["--workers", "40"]), [dc.catalog()["hex"]])
        run.arm = lambda split: dc.Arm()
        run.build()
        self.assertEqual(set(seen), {6})

    def test_the_longest_first(self):
        self.assertEqual(ds.longest_first("abc", {"a": 1, "b": 3}.get), ["c", "b", "a"])


class Suites(unittest.TestCase):
    """evis_test.py: who runs first, how many at once, and --changed."""

    TREE = {
        "tools/test_evis_a.py": "import helper\nimport unittest\n",
        "tools/test_evis_b.py": '"""Says something about tools/other/deep.py"""\nimport sys\nsys.path.insert(0, "tools/other")\nimport deep\n',
        "tools/test_evis_c.py": "import subprocess\nsubprocess.run(['bash', 'native/build.sh'])\n",
        "tools/test_pare_d.py": "from pack import part\nCODE = '''\nimport helper\n'''\n",
        "tools/test_pare_e.py": "from pathlib import Path\n(Path('x') / 'data.json').read_text()\nPath('docs').exists()\nPath('docs/guide.md')\n",
        "tools/test_pare_f.py": "import importlib\nimportlib.import_module('inner')\n",
        "tools/helper.py": "def f():\n    from other import deep\n",
        "tools/other/__init__.py": "", "tools/other/deep.py": "", "tools/other/data.json": "{}",
        "tools/pack/__init__.py": "from . import part\n", "tools/pack/part.py": "", "tools/pack/alone.py": "", "tools/pack/sub/__init__.py": "", "tools/pack/sub/inner.py": "from ..alone import x\n",
        "native/build.sh": "cc src/*.cpp\n", "native/src/x.cpp": "", "docs/about.md": "", "docs/guide.md": "", "docs/x.css": "", "Cargo.toml": "",
    }

    def setUp(self):
        self.temporary = folder()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        for name, text in self.TREE.items():
            self.write(name, text)
        self.git("init", "-q"), self.git("add", "-A"), self.git("commit", "-qm", "x")

    def write(self, name, text):
        f = self.root / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)

    def git(self, *command):
        subprocess.run(["git", "-c", "user.name=x", "-c", "user.email=x@example.com", "-C", self.root, *command], check=True, capture_output=True)

    def seen(self, *changed, suite=()):
        every = evis_test.suites((), self.root / "tools")
        chosen = {s: f for s, f in every.items() if not suite or s in suite}
        return "".join(sorted(s[-1] for s in evis_test.affected(chosen, changed, self.root, every)))

    def test_who_can_see_a_change(self):
        for f, suites in (("tools/helper.py", "ad"), ("tools/other/deep.py", "abd"), ("tools/pack/part.py", "df"), ("tools/pack/__init__.py", "df"), ("tools/pack/alone.py", "f"), ("tools/other/data.json", "be"),
                          ("native/src/x.cpp", "c"), ("native/build.sh", "c"), ("tools/test_evis_a.py", "a"), ("docs/about.md", ""), ("docs/guide.md", "e"), ("docs/x.css", "e")):
            self.assertEqual(self.seen(f), suites, f)
        self.assertEqual(self.seen("tools/pack/alone.py", "tools/test_evis_a.py"), "af")
        self.assertEqual(self.seen(), "")

    def test_everything_runs_if_nobody_knows(self):
        self.assertEqual(self.seen("Cargo.toml"), "abcdef")
        self.assertEqual(self.seen("tools/pack/part.py", "Cargo.toml"), "abcdef")
        self.assertEqual("".join(sorted(s[-1] for s in evis_test.affected(evis_test.suites((), self.root / "tools"), None, self.root))), "abcdef")

    def test_with_names(self):
        self.assertEqual(self.seen("tools/helper.py", suite=("test_evis_a", "test_evis_b")), "a")
        self.assertEqual(self.seen("tools/pack/alone.py", suite=("test_evis_a",)), "", "somebody uses it, but nobody of these")

    def test_blind_files_are_not_opened(self):
        blind = "val" + "7"
        self.write(f"tools/test_pare_{blind}_g.py", "import helper\n"), self.write(f"tools/{blind}_thing.py", "import helper\n"), self.write("tools/test_evis_a.py", f"import {blind}_thing\n")
        real, seen = Path.read_text, []
        with mock.patch.object(Path, "read_text", lambda f, *a, **k: seen.append(str(f)) or real(f, *a, **k)):
            self.assertEqual(self.seen("tools/other/deep.py"), "bdg", "nobody knows what the closed suite needs, so it runs")
            self.assertEqual(self.seen(f"tools/{blind}_thing.py"), "ag")
        self.assertTrue(seen)
        self.assertEqual([f for f in seen if blind in f], [])

    def test_what_git_says(self):
        changed = lambda ref="HEAD": evis_test.changed_files(ref, self.root)  # noqa: E731
        self.assertEqual(changed(), [])
        self.write("tools/helper.py", "x = 1\n"), self.write("tools/new.py", ""), self.write("tools/other/deep.py", "y = 1\n")
        self.git("add", "tools/other/deep.py")
        self.assertEqual(changed(), ["tools/helper.py", "tools/new.py", "tools/other/deep.py"])
        self.git("add", "-A"), self.git("commit", "-qm", "y")
        self.assertEqual((changed(), len(changed("HEAD~1"))), ([], 3))
        (self.root / "tools/new.py").unlink()
        self.assertIsNone(changed(), "a file that is gone")
        with self.assertRaises(SystemExit):
            changed("nosuch")

    def test_the_real_checkout(self):
        every = evis_test.suites()
        some = evis_test.affected(every, ["tools/evis_bench/dev84_cache.py", "tools/evis_bench/dev84_timer.py"], ROOT, every)
        self.assertLessEqual({"test_evis_dev84", "test_evis_wg0b_dev84_speed"}, set(some))
        self.assertLess(len(some), len(every) / 3)
        files = subprocess.run(["git", "--no-optional-locks", "-C", ROOT, "ls-files", "-z", "--cached", "--others", "--exclude-standard"], capture_output=True, text=True, check=True).stdout
        reach = evis_test.Reach(ROOT, [f for f in files.split("\0") if f])
        for suite, needs in (("test_pare_contract", {"tools/pare_contract/verify.py"}), ("test_evis_seq_plugin", {"llvm-plugin/evis/evis_seq.cpp", "llvm-plugin/build_evis.sh"}), ("test_evis_plugin_core", {"llvm-plugin/evis/evis_seq.cpp"})):
            self.assertLessEqual(needs, reach.closure(f"tools/{suite}.py"), suite)

    @unittest.skipUnless(importlib.util.find_spec("z3") and importlib.util.find_spec("iced_x86"), "the suites cannot be loaded without the solvers")
    def test_every_test_of_the_slow_suites_is_in_one_shard(self):
        """The real ones, loaded and not run. What unittest finds in the file is what it finds if it is asked for the shards one by one, name by name."""
        code = """
import collections, importlib, json, sys, unittest
sys.path.insert(0, sys.argv[1])
name, asked = sys.argv[2], json.loads(sys.argv[3])
def names(suite):
    return [n for t in suite for n in names(t)] if isinstance(suite, unittest.TestSuite) else [suite.id()]
m, whole, shards = importlib.import_module(name), unittest.TestLoader(), []
for a in asked:
    x = unittest.TestLoader()
    if a[0] == ".":  # test_pare_contract.py makes -k out of it
        x.testNamePatterns = [f"*{a}*"]
    shards += names(x.loadTestsFromModule(m) if a[0] == "." else x.loadTestsFromName(a, m))
print(json.dumps([sorted(names(whole.loadTestsFromModule(m))), sorted(shards)]))
"""
        every = evis_test.suites()
        slow = [*evis_test.FOLDERS, "test_evis_vec_plugin", "test_pare_opt_x86_ext_ifconv", "test_pare_opt_x86_ext_isa"]
        env = evis_test.environment("fast", 1)

        def look(suite):
            found, _ = evis_test.loaded(every[suite], env)
            asked = [evis_test.ASKED.get(suite, "{}").format(k) for k in found]
            r = subprocess.run([sys.executable, "-B", "-c", code, TOOLS, suite, json.dumps(asked)], cwd=ROOT, env=env, capture_output=True, text=True, check=True)
            return found, *json.loads(r.stdout.splitlines()[-1])
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            for suite, (found, whole, shards) in zip(slow, pool.map(look, slow)):
                self.assertGreater(len(found), 1, suite)
                self.assertEqual(shards, whole, f"{suite}: a test is missing, or runs twice")
                self.assertEqual(sum(found.values()), len(whole), suite)
                self.assertLessEqual(set(evis_test.classes(every[suite])), set(found), suite)
                self.assertTrue(suite in evis_test.FOLDERS or not evis_test.fixed_folder(every[suite]), f"{suite}: two classes could get in each other's way")

    def test_the_slowest_first(self):
        chosen = [("a", None, (), ""), ("b", None, (), "own tier"), ("c", None, (), ""), ("d", None, (), "")]
        self.assertEqual([c[0] for c in evis_test.slowest_first(chosen, {"a": 5.0, "b own tier": 50.0, "b": 1.0, "d": 7.0})], ["c", "b", "d", "a"])

    def test_how_many_at_once(self):
        self.assertEqual([evis_test.side_by_side("auto", w, n) for w, n in ((1, 9), (2, 9), (6, 9), (6, 3), (6, 0))], [1, 2, 4, 3, 1])
        self.assertEqual(evis_test.side_by_side(2, 6, 9), 2)

    def test_the_whole_way(self):
        """Four suites with two workers: never more than two at once, the slowest first, and only those that can see the change."""
        d, text = self.root / "tools", "import time, unittest\nclass A(unittest.TestCase):\n    def test_a(self):\n        a = time.time(); time.sleep({}); open({!r}, 'a').write(f'{{a}} {{time.time()}} {}\\n')\nunittest.main()\n"
        for f in d.glob("test_*.py"):
            f.unlink()
        self.write("tools/slow.py", "")
        for name, seconds in (("w", 0.3), ("x", 0.6), ("y", 0.3), ("z", 0.3)):
            self.write(f"tools/test_evis_{name}.py", ("import slow\n" if name in "xy" else "") + text.format(seconds, str(self.root / "log.txt"), name))
        self.write(".gitignore", "target\nhistory.*\nlog.txt\n")
        self.git("add", "-A"), self.git("commit", "-qm", "z")
        (self.root / "history.json").write_text(json.dumps({"fast": {"test_evis_w": 1.0, "test_evis_x": 9.0, "test_evis_y": 2.0, "test_evis_z": 3.0}}))

        def go(*argv):
            (self.root / "log.txt").unlink(missing_ok=True)
            code = f"import sys; from pathlib import Path; sys.path.insert(0, {str(TOOLS)!r}); import evis_test as e; e.TOOLS = Path({str(d)!r}); e.ROOT = e.TOOLS.parent; e.suites.__defaults__ = ((), e.TOOLS); sys.exit(e.main(sys.argv[1:]))"
            r = subprocess.run([sys.executable, "-B", "-c", code, "--fast", "--workers", "2", "--jobs", "auto", *argv], capture_output=True, text=True, env={**os.environ, "EVIS_TEST_HISTORY": str(self.root / "history.json")})
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            rows = sorted((float(a), float(b), n) for a, b, n in (x.split() for x in (self.root / "log.txt").read_text().splitlines())) if (self.root / "log.txt").exists() else []
            return rows, r.stdout
        rows, _ = go()
        self.assertEqual({n for *_, n in rows[:2]}, {"x", "z"})
        self.assertEqual(len(rows), 4)
        self.assertLessEqual(max(sum(a <= t < b for a, b, _ in rows) for t, _, _ in rows), 2)
        rows, said = go("--changed")
        self.assertEqual(rows, [], said)
        self.write("tools/slow.py", "x = 1\n")
        rows, said = go("--changed")
        self.assertEqual({n for *_, n in rows}, {"x", "y"})
        self.assertIn("Cannot see the change, so not run: test_evis_w, test_evis_z", said)
        with self.assertRaises(SystemExit), open(os.devnull, "w") as null, mock.patch.object(sys, "stderr", null):
            evis_test.main(["--jobs", "3", "--workers", "2"])


class Hygiene(unittest.TestCase):
    def test_no_blind_split_is_named(self):
        blind = re.compile("|".join(("val" + "[3-9]", "seal" + "ed")), re.I)
        for f in OURS:
            self.assertIsNone(blind.search(f.read_text(encoding="utf-8")), f)


if __name__ == "__main__":
    unittest.main(verbosity=2)

#!/usr/bin/env python3
"""Three things that save time and must not cost a result.

    python3 -B tools/test_evis_infra6.py [Class.test ...]

EVIS_INFRA6_CACHED_SOURCES=1 uses the generated development programs in the same read-only cache as Cached. It requires
a complete source entry per split and never falls back to the benchmark catalog.

`Reach`, `Linker` and `Cached` are about the digest of a workload (evis_bench/dev84_select.py). They compile small files with rustc and the assembler, change one thing, and look at
whose digest is another one. `Parts` and `Smoke` are about classes that evis_test.py runs in several parts: every test once, or the run fails. `Watchdog` is about
the workers of pare_contract/census.py: one that hangs in a solver gets killed, and nobody else notices.
"""
import collections
import contextlib
import ctypes
import fnmatch
import functools
import hashlib
import importlib
import io
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # a crash is not dumped, which can stall WSL
os.environ["EVIS_NO_PROOF_CACHE"] = "1"  # what is tested here must not come from an earlier run
TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import evis_test  # noqa: E402
from evis_bench import dev84_cache as dc, dev84_select as ds  # noqa: E402
from pare_contract import census  # noqa: E402

WORK = ROOT / "target/infra6-test"
CACHE = Path(os.environ.get("EVIS_DEV_CACHE") or Path.home() / ".cache/evis-dev84-cache")
RUST_LLD = next(iter(sorted((Path.home() / ".rustup/toolchains").glob("nightly-2026-08-15*/lib/rustlib/*/bin/rust-lld"))), None)


@functools.lru_cache(None)
def program_and_names(split):
    """Use a complete generated Cargo package when the catalog is unavailable."""
    if os.environ.get("EVIS_INFRA6_CACHED_SOURCES") != "1":
        return "\n".join(dc.program(split).values()), sorted(w.name for w in dc.catalog().values() if w.split == split)
    root = CACHE / "sources" / split
    ready = (p for p in root.glob("*/.ready") if re.fullmatch("[0-9a-f]{64}", p.parent.name))
    package = max(ready, key=lambda p: p.stat().st_mtime, default=None)
    if package is None:
        raise FileNotFoundError(f"no complete generated program for {split} in {root}")
    text = "\n".join((package.parent / "bin" / name).read_text() for name in ("src/main.rs", "Cargo.toml", "Cargo.lock"))
    names = sorted(set(re.findall(r"\bfn work_(\w+)\b", text)))
    if len(names) != dc.SPLITS[split]:
        raise AssertionError(f"{split}: expected {dc.SPLITS[split]} workloads, found {len(names)}")
    return text, names


def folder():
    WORK.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=WORK)


def run(*argv, **k):
    r = subprocess.run([str(a) for a in argv], capture_output=True, text=True, **k)
    if r.returncode:
        raise AssertionError(f"{' '.join(map(str, argv))}\n{r.stderr[-3000:]}")
    return r.stdout


# -- object files ----------------------------------------------------------------------------------------------------------

@functools.lru_cache(None)
def rust(text, crate="dep", kind="lib", *flags):
    """The object file that rustc makes of a crate, or its .rlib"""
    with folder() as d:
        (Path(d) / "x.rs").write_text(text)
        run("rustc", "--edition=2021", "--crate-name", crate, "--crate-type", kind, "-Copt-level=2", "-Ccodegen-units=1", *(() if kind == "rlib" else ("--emit=obj",)), *flags, "-o", "out", "x.rs", cwd=d)
        return (Path(d) / "out").read_bytes()


@functools.lru_cache(None)
def assembled(text):
    with folder() as d:
        (Path(d) / "x.s").write_text(text)
        run("cc", "-c", "-o", "out", "x.s", cwd=d)
        return (Path(d) / "out").read_bytes()


def archive(*files):
    """An .rlib, made by `ar`, of [(name, content)]"""
    with folder() as d:
        for name, data in files:
            (Path(d) / name).write_bytes(data)
        run("ar", "rcsD", "out.a", *(n for n, _ in files), cwd=d)
        return (Path(d) / "out.a").read_bytes()


WORKLOADS = """
extern "C" { fn foo(x: u64) -> u64; fn bar(x: u64) -> u64; }
#[no_mangle] #[inline(never)] pub extern "C" fn work_a(x: u64) -> u64 { unsafe { foo(x ^ 1).rotate_left(7) } }
#[no_mangle] #[inline(never)] pub extern "C" fn work_b(x: u64) -> u64 { unsafe { bar(x ^ 2).rotate_left(9) } }
"""


def library(foo=101, bar=103, shared=107, unused=109, table=113, more="", last=""):
    """`foo` is what work_a needs, `bar` is for work_b, both use `shared`, and nobody the last one. `table` is only read by `foo`, and calls through it as well.
    Names like `unused` would count for everybody: the C library has one that ends like that."""
    return f"""
{more}
#[inline(never)] fn shared(x: u64) -> u64 {{ x.wrapping_mul({shared}) ^ x >> 5 }}
#[inline(never)] fn first(x: u64) -> u64 {{ x + 1 }}
#[inline(never)] fn second(x: u64) -> u64 {{ x.wrapping_mul(x) + {table} }}
static TABLE: [fn(u64) -> u64; 2] = [first, second];
#[no_mangle] #[inline(never)] pub extern "C" fn foo(x: u64) -> u64 {{ shared(x).wrapping_add(TABLE[(x & 1) as usize](x)) ^ {foo} }}
#[no_mangle] #[inline(never)] pub extern "C" fn bar(x: u64) -> u64 {{ assert!(x != {bar}, "not this one"); shared(x) }}
#[no_mangle] #[inline(never)] pub extern "C" fn nobody_uses(x: u64) -> u64 {{ x / {unused} }}
{last}
"""


def function(name, number, *calls, section=None, how=".globl"):
    """A function in assembler, which adds a number and calls some others"""
    section = section or f'.text.{name},"ax",@progbits'
    return f".section {section}\n{how} {name}\n.type {name},@function\n{name}:\n  lea {number}(%rdi), %rax\n" + "".join(f"  call {c}@PLT\n" for c in calls) + f"  ret\n.size {name}, .-{name}\n"


PROGRAM = "0-app.0.rcgu.o", "1-libdep.rlib"  # as keep_link.sh names them


class Objects(unittest.TestCase):
    def link(self, *files, std=(), packages=("libdep.rlib",), names="ab"):
        """({workload: digest}, {workload: why there is none}, {workload: why everything counts for it}) for [(name, content)]"""
        with folder() as d:
            relink = Path(d) / "relink"
            relink.mkdir()
            for i, (name, data) in enumerate(files):
                (relink / f"{i}-{name}").write_bytes(data)
            args = ["-o", f"{d}/out"]
            if std:
                (Path(d) / "target").mkdir()
                (Path(d) / "target/libstd.rlib").write_bytes(archive(*std))
                args.append(f"{d}/target/libstd.rlib")
            (relink / "args").write_text("\n".join(args) + "\n")
            packages = {p: p for p in packages}
            got, why = ds.code_digests(relink, list(names), packages, {})
            fell = {}
            with contextlib.suppress(ds.Unclear):
                link, _ = ds.linked(relink, packages)
                for w in names:
                    with contextlib.suppress(ds.Unclear):
                        fell[w] = link.code(w)[1]
            return got, why, {w: x for w, x in fell.items() if x}

    def clean(self, *files, **k):
        """The digests, if all of them come from what can be reached and nothing else"""
        got, why, fell = self.link(*files, **k)
        self.assertEqual((why, fell), ({}, {}))
        return got

    def other(self, before, after):
        self.assertTrue(all(before.values()) and all(after.values()))
        return "".join(sorted(w for w in before if before[w] != after[w]))


class Reach(Objects):
    """Who is measured again when something changes?"""

    CHANGES = ({"foo": 211}, "a"), ({"bar": 223}, "b"), ({"shared": 227}, "ab"), ({"unused": 229}, ""), ({"table": 233}, "a")

    def test_a_library(self):
        """The .rlib as rustc writes it, with its lib.rmeta"""
        app = "app.0.rcgu.o", rust(WORKLOADS, "app")
        before = self.clean(app, ("libdep.rlib", rust(library(), kind="rlib")))
        self.assertNotEqual(before["a"], before["b"])
        self.assertEqual(before, self.clean(app, ("libdep.rlib", rust(library(), kind="rlib"))))
        for change, who in self.CHANGES:
            self.assertEqual(self.other(before, self.clean(app, ("libdep.rlib", rust(library(**change), kind="rlib")))), who, change)

    def test_the_other_files_of_the_program(self):
        """The same functions in a second object file of the program itself, next to that with the workloads"""
        app = "app.0.rcgu.o", rust(WORKLOADS, "app")
        before = self.clean(app, ("app.1.rcgu.o", rust(library())))
        for change, who in self.CHANGES:
            self.assertEqual(self.other(before, self.clean(app, ("app.1.rcgu.o", rust(library(**change))))), who, change)

    def test_through_several_files(self):
        """From the program to one library, from there to another one, and back to the program"""
        def files(helper=1, back=2, left=3):
            return (("app.0.rcgu.o", rust(WORKLOADS, "app")), ("app.1.rcgu.o", assembled(function("way_home_again", back))), ("libdep.rlib", archive(("one.o", assembled(function("foo", 1, "helper"))), ("two.o", assembled(function("bar", 5))))),
                    ("libmore.rlib", archive(("three.o", assembled(function("helper", helper, "way_home_again") + function("nobody_uses", left))))))
        both = "libdep.rlib", "libmore.rlib"
        before = self.clean(*files(), packages=both)
        for change, who in (({"helper": 7}, "a"), ({"back": 7}, "a"), ({"left": 7}, "")):
            self.assertEqual(self.other(before, self.clean(*files(**change), packages=both)), who, change)

    def test_one_more_function_is_no_change(self):
        """rustc numbers constants and local names anew, and all sections move. Nothing of that counts."""
        app = "app.0.rcgu.o", rust(WORKLOADS, "app")
        text = "#[no_mangle] #[inline(never)] pub extern \"C\" fn a_new_one(x: u64) -> u64 { assert!(x != 77, \"a text of its own\"); assert!(x < 1 << 40, \"and one more\"); shared(x) / 3 }"
        a, b = rust(library()), rust(library(last=text))
        self.assertNotEqual(len(ds.Elf(a).sections), len(ds.Elf(b).sections))
        self.assertEqual(self.other(self.clean(app, ("libdep.rlib", archive(("dep.o", a)))), self.clean(app, ("libdep.rlib", archive(("dep.o", b))))), "")

    def test_what_runs_before_main(self):
        """Nobody calls it by a relocation, so it counts for everybody, and with it all that it calls and all that is in its file."""
        app = "app.0.rcgu.o", rust(WORKLOADS, "app")
        for section in (".init_array", ".fini_array", ".ctors", ".preinit_array", ".init_array.00100"):
            def files(start=1, called=2, neighbour=3, foo=101):
                kind = f"@{section[1:].split('.')[0]}" if section != ".ctors" else "@progbits"
                early = function("start", start, "called", how=".local") + function("neighbour", neighbour) + f'.section {section},"aw",{kind}\n.quad start\n'
                return app, ("libdep.rlib", archive(("dep.o", rust(library(foo=foo))), ("early.o", assembled(early)), ("more.o", assembled(function("called", called)))))
            before = self.clean(*files())
            for change, who in (({"start": 7}, "ab"), ({"called": 7}, "ab"), ({"neighbour": 7}, "ab"), ({"foo": 7}, "a")):
                self.assertEqual(self.other(before, self.clean(*files(**change))), who, (section, change))
        early = '#[used] #[link_section = ".init_array"] static EARLY: extern "C" fn() = early;\nextern "C" fn early() { std::hint::black_box(%d); }'
        before, after = (self.clean(app, ("libdep.rlib", archive(("dep.o", rust(library(more=early % n)))))) for n in (3001, 3002))
        self.assertEqual(self.other(before, after), "ab", "as Rust does it")

    def test_sections_that_are_found_by_name(self):
        app = "app.0.rcgu.o", rust(WORKLOADS, "app")
        listed = '#[used] #[link_section = "my_list"] static ITEM: u64 = %d;'
        before, after = (self.clean(app, ("libdep.rlib", archive(("dep.o", rust(library(more=listed % n)))))) for n in (3001, 3002))
        self.assertEqual(self.other(before, after), "ab", "a section with an unusual name")
        for asks in ("__start_my_list", "__stop_my_list", "dlsym"):
            def files(unused):
                return app, ("libdep.rlib", archive(("dep.o", assembled(function("foo", 1, asks) + function("bar", 2))), ("more.o", assembled(function("nobody_uses", unused)))))  # noqa: B023
            (before, _, fell), (after, _, _) = self.link(*files(1)), self.link(*files(2))
            self.assertEqual((self.other(before, after), set(fell)), ("a", {"a"}), "whoever asks for that can reach any file, the others cannot")

    def test_one_name_in_two_files(self):
        """The linker takes one of them. If both are the same it does not matter which. If not, everything counts for whoever needs it."""
        app = "app.0.rcgu.o", rust(WORKLOADS, "app")
        for how in (".weak", ".globl"):
            def files(one=1, two=1, unused=3):
                return app, ("libdep.rlib", archive(("one.o", assembled(function("foo", 1, "twice") + function("bar", 2, "twice") + function("twice", one, how=how))),  # noqa: B023
                                                    ("two.o", assembled(function("twice", two, how=how))), ("three.o", assembled(function("nobody_uses", unused)))))  # noqa: B023
            same = self.clean(*files())
            for change in ({"one": 7}, {"two": 7}, {"one": 7, "two": 7}):
                after, _, fell = self.link(*files(**change))
                self.assertEqual((self.other(same, after), set(fell)), ("ab", set() if len(change) == 2 else {"a", "b"}), change)
            (before, _, _), (after, _, _) = (self.link(*files(two=7, unused=n)) for n in (3, 4))
            self.assertEqual(self.other(before, after), "ab", "everything counts, also what nobody uses")

    def test_a_weak_function(self):
        def files(number, weak="twice"):
            return ("app.0.rcgu.o", rust(WORKLOADS, "app")), ("libdep.rlib", archive(("one.o", assembled(function("foo", 1, "twice") + function("bar", 2, "twice") + function("twice", number, how=".weak")))))
        self.assertEqual(self.other(self.clean(*files(1)), self.clean(*files(2))), "ab")

    def test_whoever_can_do_without_it(self):
        """A weak reference does not make the linker take the file. So whether the function is there depends on what else is linked."""
        weak = ".weak perhaps\n" + function("foo", 1, "perhaps") + function("bar", 2)
        app = "app.0.rcgu.o", rust(WORKLOADS, "app")
        nobody = self.clean(app, ("libdep.rlib", archive(("one.o", assembled(weak)))))
        got, _, fell = self.link(app, ("libdep.rlib", archive(("one.o", assembled(weak)), ("two.o", assembled(function("perhaps", 1))))))
        self.assertEqual((self.other(nobody, got), set(fell)), ("a", {"a"}))

    def test_groups(self):
        """The linker keeps one COMDAT group of each name and throws the others away, whatever is in them."""
        def group(name, number, local, how=".globl"):
            return function(local, number, section=f'.text.{local},"axG",@progbits,{name},comdat', how=how)
        app = "app.0.rcgu.o", rust(WORKLOADS, "app")

        def files(one=1, two=1):
            return app, ("libdep.rlib", archive(("one.o", assembled(function("foo", 1, "one") + function("bar", 2) + group("g", one, "one"))), ("two.o", assembled(group("g", two, "two") + function("nobody_uses", 4)))))
        (before, _, fell), (after, _, _) = self.link(*files()), self.link(*files(two=7))
        self.assertEqual((self.other(before, after), set(fell)), ("", set()), "a global name leads to the only file that has it")

        def inner(two=1):
            return app, ("libdep.rlib", archive(("one.o", assembled(group("g", 1, "one", ".local") + function("foo", 1).replace("  ret", "  jmp one") + function("bar", 2))), ("two.o", assembled(group("g", two, "two")))))
        (before, _, fell), (after, _, _) = self.link(*inner()), self.link(*inner(two=7))
        self.assertEqual((self.other(before, after), set(fell)), ("a", {"a"}), "a local name in a group that may be thrown away")

    def test_no_table_of_symbols(self):
        """Nobody can say what is in it, so it counts for everybody."""
        app = "app.0.rcgu.o", rust(WORKLOADS, "app")

        def files(number, foo=1):
            with folder() as d:
                (Path(d) / "x.o").write_bytes(assembled(function("hidden", number)))
                run("strip", "--strip-all", "x.o", cwd=d)
                bare = (Path(d) / "x.o").read_bytes()
            self.assertIsNone(ds.Elf(bare).symtab)
            return app, ("libdep.rlib", archive(("one.o", assembled(function("foo", foo) + function("bar", 2))), ("bare.o", bare)))
        before = self.clean(*files(1))
        self.assertEqual(self.other(before, self.clean(*files(2))), "ab")
        self.assertEqual(self.other(before, self.clean(*files(1, foo=9))), "a", "the other files still say what they need")

    def test_what_the_standard_library_calls(self):
        """A program can have a function that std asks for by name, as with `getrandom`. No relocation of the program leads there."""
        app = "app.0.rcgu.o", rust(WORKLOADS, "app")
        std = ("std.o", assembled(function("std_thing", 1, "crate_has_it"))),

        def files(hook=1, unused=2):
            return app, ("libdep.rlib", archive(("one.o", assembled(function("foo", 1) + function("bar", 2))), ("two.o", assembled(function("crate_has_it", hook) + function("nobody_uses", unused)))))
        for asked, who in ((std, "ab"), ((("std.o", assembled(function("std_thing", 1))),), "")):
            before = self.clean(*files(), std=asked)
            self.assertEqual(self.other(before, self.clean(*files(hook=7), std=asked)), who)
            self.assertEqual(self.other(before, self.clean(*files(unused=7), std=asked)), "")

        def for_c(number):
            return app, ("libdep.rlib", archive(("one.o", assembled(function("foo", 1) + function("bar", 2))), ("two.o", assembled(function("malloc", number)))))
        self.assertEqual(self.other(self.clean(*for_c(1)), self.clean(*for_c(2))), "ab", "a malloc of its own")
        with self.subTest("std has the same name"):
            has = ("std.o", assembled(function("foo", 9))),
            _, _, fell = self.link(*files(), std=has)
            self.assertEqual(set(fell), {"a"})

    def test_files_of_unknown_origin(self):
        """A library that no package is known for, and C code. All of it counts, for everybody."""
        app = "app.0.rcgu.o", rust(WORKLOADS, "app")

        def files(unused, name):
            return app, (name, archive(("one.o", assembled(function("foo", 1) + function("bar", 2) + function("nobody_uses", unused)))))
        for name, packages, who in (("libdep.rlib", ("libdep.rlib",), ""), ("libdep.rlib", (), "ab"), ("libthing.a", (), "ab")):
            self.assertEqual(self.other(self.clean(*files(1, name), packages=packages), self.clean(*files(2, name), packages=packages)), who, name)

    def test_what_cannot_be_read(self):
        """No digest, and whoever has none is measured."""
        app, good = ("app.0.rcgu.o", rust(WORKLOADS, "app")), archive(("dep.o", rust(library())))
        for bad in (good[:-50], b"x" * 200, archive(("dep.o", rust(library())[:-200])), archive(("dep.o", b"int main() {}"))):
            got, why, _ = self.link(app, ("libdep.rlib", bad))
            self.assertEqual((got, set(why)), ({"a": None, "b": None}, {"a", "b"}))
        got, why, _ = self.link(app, ("libdep.rlib", good), names="abc")
        self.assertEqual((got["c"], set(why)), (None, {"c"}))

    def test_main_hands_over_data_and_no_code(self):
        """Nobody follows `main`. So a workload must not get a function from there, as a pointer or behind a `dyn`."""
        code = re.compile(r"\bdyn\b|\bfn\s*\(|\bimpl\s+Fn")
        self.assertTrue(all(code.search(x) for x in ("a: &dyn Read", "f: fn(u8) -> u8", "f: impl Fn(u8)")))
        for split in dc.SPLITS:
            text, names = program_and_names(split)
            taken = re.findall(r"fn (work_\w+)(<[^>]*>)?\(([^{]*?)\)\s*(?:->[^{]*)?\{", text)
            self.assertEqual({n for n, *_ in taken}, {f"work_{n}" for n in names})
            self.assertEqual([n for n, generic, given in taken if code.search(given) or "Fn" in generic], [])
            self.assertIsNone(re.search(r"\bstatic\b[^;=]*(\bdyn\b|\bfn\s*\()", text), "nor through a static")

    def test_the_version_counts(self):
        files = ("app.0.rcgu.o", rust(WORKLOADS, "app")), ("libdep.rlib", archive(("dep.o", rust(library()))))
        self.assertGreaterEqual(ds.VERSION, 2)
        before = self.clean(*files)
        with mock.patch.object(ds, "VERSION", 1):
            self.assertEqual(self.other(before, self.clean(*files)), "ab")


# -- a second opinion -------------------------------------------------------------------------------------------------------

def kept(files, roots, where):
    """{(file, section)} that lld takes for the `roots` with --gc-sections"""
    r = subprocess.run([RUST_LLD, "-flavor", "gnu", "-shared", "-Bsymbolic", "--gc-sections", "-z", "nostart-stop-gc", "-z", "notext", "--unresolved-symbols=ignore-all", "--icf=none", "--allow-multiple-definition", "--noinhibit-exec", "--version-script=/dev/stdin",
                        *(x for n in roots for x in ("-u", n)), "-Map", f"{where}/map", "-o", f"{where}/out", *files], input="{ global: %s; local: *; };" % "; ".join(roots), capture_output=True, text=True)
    if r.returncode:
        raise AssertionError(r.stderr[-3000:])
    found = set()
    for line in Path(f"{where}/map").read_text().splitlines():
        if m := re.fullmatch(r"\s*[0-9a-f]+\s+[0-9a-f]+\s+([0-9a-f]+)\s+\d+\s+(/.*?):\((.*)\)", line):
            if int(m[1], 16):
                name = Path(re.sub(r"\(.*", "", m[2])).name.split("-", 1)[1]
                found.add((name + (m[2][m[2].index("("):] if "(" in m[2] else "()"), m[3]))
    return found


def said(found):
    """Without what is never loaded, and without the tables for unwinding: lld keeps those of all functions, needed or not (`scanEhFrameSection`)."""
    return {(f, s) for f, s in found if not re.match(r"\.(gcc_except_table|eh_frame|data\.(rel\.local\.)?DW\.ref|debug_(?!gdb)|comment|note)", s)}


@unittest.skipUnless(RUST_LLD, "needs lld")
class Linker(Objects):
    """The rules of `Link` were written down from what linkers do. Here a real one says what it takes."""

    def compare(self, relink, link, w, where):
        roots = [n for n, *_ in link.roots(f"work_{w}")]
        files = [f for f in sorted(relink.iterdir(), key=lambda f: int(f.name.split("-")[0]) if f.name != "args" else -1) if f.name != "args" and f.suffix in (".o", ".rlib", ".a")]
        theirs = said(kept(files, [*roots, *link.called], where))
        _, _, places = link.walk(link.roots(f"work_{w}"), link.called)
        ours = {(link.files[o][0], link.files[o][1].section_name(s)) for o, s in places}
        whole = {link.files[o][0] for o in link.whole}
        return theirs, {x for x in theirs - ours if x[0] not in whole}

    def test_small_files(self):
        with folder() as d:
            relink = Path(d) / "relink"
            relink.mkdir()
            (relink / "0-app.0.rcgu.o").write_bytes(rust(WORKLOADS, "app"))
            (relink / "1-libdep.rlib").write_bytes(rust(library(), kind="rlib"))
            (relink / "args").write_text("")
            link, _ = ds.linked(relink, {"libdep.rlib": "dep"})
            for w, has, has_not in (("a", ".text.foo", ".text.bar"), ("b", ".text.bar", ".text.foo")):
                theirs, missing = self.compare(relink, link, w, d)
                self.assertEqual(missing, set())
                names = {s for _, s in theirs}
                self.assertTrue(has in names and has_not not in names, names)

    def test_a_missing_reference_would_show(self):
        """If the walk forgot the calls, this comparison would say so."""
        with folder() as d:
            relink = Path(d) / "relink"
            relink.mkdir()
            (relink / "0-app.0.rcgu.o").write_bytes(rust(WORKLOADS, "app"))
            (relink / "1-libdep.rlib").write_bytes(rust(library(), kind="rlib"))
            (relink / "args").write_text("")
            real = ds.Elf.piece
            with mock.patch.object(ds.Elf, "piece", lambda self, section, at: (real(self, section, at)[0], [x for x in real(self, section, at)[1] if x[1] != 4])):  # R_X86_64_PLT32
                _, missing = self.compare(relink, ds.linked(relink, {"libdep.rlib": "dep"})[0], "a", d)
            self.assertTrue(missing)


# -- the real programs ------------------------------------------------------------------------------------------------------

def plain(split, flavour):
    """The folder of the newest plain program of a split, None if there is none. Only read."""
    assert split in dc.SPLITS and flavour in dc.FLAVOURS
    some = [f for f in (CACHE / "plain" / split).glob(f"{flavour}-*") if (f / "relink/args").exists() and (f / "target").exists()] if CACHE.exists() else []
    return max(some, key=lambda f: f.stat().st_mtime, default=None)


class Cached(Linker):
    """The programs with the 84 workloads, as they are in the cache of dev84.py. They are read and never written."""

    test_small_files = test_a_missing_reference_would_show = None

    def programs(self):
        found = [(s, f, p) for s in dc.SPLITS for f in ("count", "wall64") if (p := plain(s, f))]
        if not found:
            self.skipTest(f"nothing in {CACHE}")
        return found

    def test_all_of_them_without_doubt(self):
        seen = collections.Counter()
        for split, flavour, place in self.programs():
            _, names = program_and_names(split)
            packages = ds.packages_of(place / "target", dc.TRIPLE)
            got, why = ds.code_digests(place / "relink", names, packages, {})
            link, _ = ds.linked(place / "relink", packages)
            self.assertEqual((why, {w: x for w in names if (x := link.code(w)[1])}), ({}, {}), (split, flavour))
            self.assertEqual(len(set(got.values())), len(names))
            seen[flavour] += len(names)
        print(f"plain workloads whose digest covers only what they can reach: {dict(seen)}", file=sys.stderr)

    def test_lld_takes_nothing_else(self):
        """The workloads are local functions, so they are made global in a copy."""
        for split, flavour, place in self.programs():
            if flavour != "count":
                continue
            packages = ds.packages_of(place / "target", dc.TRIPLE)
            _, names = program_and_names(split)
            with folder() as d:
                relink = Path(d) / "relink"
                relink.mkdir()
                before, _ = ds.linked(place / "relink", packages)
                roots = {n for w in names for n, *_ in before.roots(f"work_{w}")}
                (Path(d) / "roots").write_text("".join(f"{n}\n" for n in sorted(roots)))
                for f in (place / "relink").iterdir():
                    if f.suffix == ".o" and any(n.encode() in f.read_bytes() for n in roots):
                        run("objcopy", f"--globalize-symbols={d}/roots", f, relink / f.name)
                    elif f.name == "args":
                        (relink / f.name).write_text(f.read_text())
                    else:
                        (relink / f.name).symlink_to(f)
                link, _ = ds.linked(relink, packages)
                sizes = []
                for w in names if os.environ.get("EVIS_TEST_TIER") != "fast" else names[::6]:
                    theirs, missing = self.compare(relink, link, w, d)
                    self.assertEqual(missing, set(), (split, w))
                    sizes.append(len(theirs))
                self.assertGreater(min(sizes), 1)


# -- classes in several parts -----------------------------------------------------------------------------------------------

LONG = """import os, time, unittest
class Case(unittest.TestCase):
    def tearDown(self):
        with open(os.environ["I_RAN"], "a") as f:
            f.write(f"{self.id().split('.', 1)[1]} {os.getpid()}\\n")
class Long(Case):
    @classmethod
    def setUpClass(cls):
        with open(os.environ["I_RAN"], "a") as f:
            f.write(f"set-up {os.getpid()}\\n")
    def test_written(self): pass
    def helper(self): raise SystemExit("this is no test")
for i in range(8):  # as `Model` of test_pare_opt_x86_ext_isa.py gets its tests
    setattr(Long, f"test_{i}", lambda self, i=i: time.sleep(0.02 * i))
class Short(Case):
    def test_a(self): pass
    def test_b(self): pass
class Few(Case):
    def test_a(self): pass
    def test_b(self): pass
    def test_c(self): pass
"""
MAIN = "if __name__ == '__main__':\n    unittest.main()\n"
ALL_LONG = sorted(["test_written", *(f"test_{i}" for i in range(8))])


class Parts(unittest.TestCase):
    def go(self, d, text, *argv, times=(), **env):
        """(what evis_test.py says, {name: row}, [(test, process)], the times it keeps) for a suite `test_evis_long`"""
        d = Path(d)
        (d / "test_evis_long.py").write_text(text)
        (d / "ran").write_text("")
        (d / "history.json").write_text(json.dumps({"fast": dict(times or {"test_evis_long": 500.0, "test_evis_long.Long": 280.0, "test_evis_long.Few": 280.0, "test_evis_long.Short": 5.0})}))
        code = f"import sys; from pathlib import Path; sys.path.insert(0, {str(TOOLS)!r}); import evis_test as e; e.TOOLS = Path({str(d)!r}); e.ROOT = e.TOOLS; e.suites.__defaults__ = ((), e.TOOLS); sys.exit(e.main(sys.argv[1:]))"
        r = subprocess.run([sys.executable, "-B", "-c", code, "--fast", "--workers", "4", *argv], capture_output=True, text=True, env={**os.environ, "EVIS_TEST_HISTORY": str(d / "history.json"), "I_RAN": f"{d}/ran", **env})
        rows = json.loads((d / "target/evis-test/fast/results.json").read_text())["suites"]
        return r, {x["suite"]: x for x in rows}, [tuple(x.split()) for x in (d / "ran").read_text().splitlines()], json.loads((d / "history.json").read_text())["fast"]

    def test_every_test_runs_once(self):
        """Also those that the class only gets while the file is loaded"""
        with folder() as d:
            r, rows, ran, kept_ = self.go(d, LONG + MAIN, "--jobs", "4")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            tests = [n for n, _ in ran if n != "set-up"]
            self.assertEqual(sorted(tests), sorted([f"Long.{t}" for t in ALL_LONG] + ["Short.test_a", "Short.test_b", "Few.test_a", "Few.test_b", "Few.test_c"]))
            self.assertEqual(set(rows), {"test_evis_long.Short", "test_evis_long.Few", *(f"test_evis_long.Long-{i}of3" for i in (1, 2, 3))}, "280 s are three parts of 90, and three tests are too few")
            self.assertEqual(sorted(rows[f"test_evis_long.Long-{i}of3"]["tests"] for i in (1, 2, 3)), [3, 3, 3])
            self.assertEqual(len({p for n, p in ran if n == "set-up"}), 3, "setUpClass runs in every part")
            self.assertIn("test_evis_long in 5 shards (Long in 3): 14 tests", r.stdout)
            self.assertIn("1 of 1 suites passed", r.stdout)
            self.assertEqual((kept_["test_evis_long"], kept_["test_evis_long.Long"]), (500.0, 280.0), "the times of the whole are not touched")
            self.assertLessEqual({f"test_evis_long.Long.{t}" for t in ALL_LONG}, set(kept_))
            self.assertGreaterEqual(kept_["test_evis_long.Long.test_7"], 0.14)

            # The next run cuts by these times: the longest test leads one part, and no part is much longer than it has to be.
            kept_ = {k: 1000 * s if ".Long.test_" in k else s for k, s in kept_.items()}
            r, rows, ran, _ = self.go(d, LONG + MAIN, "--jobs", "4", times=kept_)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertEqual(sorted(n for n, _ in ran if n.startswith("Long.")), [f"Long.{t}" for t in ALL_LONG])
            by = collections.defaultdict(float)
            for n, p in ran:
                by[p] += kept_.get(f"test_evis_long.{n}", 0) if n.startswith("Long.") else 0
            some = [x for x in by.values() if x]
            self.assertEqual(len(some), 3)
            self.assertLess(max(some) - min(some), 140)

    def test_no_shard(self):
        with folder() as d:
            r, rows, ran, kept_ = self.go(d, LONG + MAIN, "--jobs", "4", "--no-shard")
            self.assertEqual((r.returncode, set(rows), rows["test_evis_long"]["tests"]), (0, {"test_evis_long"}, 14), r.stdout + r.stderr)
            self.assertEqual(len({p for _, p in ran}), 1)
            self.assertFalse([k for k in kept_ if "test_evis_long.Long.test" in k])
            r, rows, ran, _ = self.go(d, LONG + MAIN, "--jobs", "1")
            self.assertEqual((r.returncode, set(rows), len({p for _, p in ran})), (0, {"test_evis_long"}, 1), "nor with one job")

    def test_a_suite_with_one_class(self):
        with folder() as d:
            text = LONG[:LONG.index("class Short")] + MAIN
            r, rows, ran, _ = self.go(d, text, "--jobs", "2", times={"test_evis_long": 200.0, "test_evis_long.Long": 200.0})
            self.assertEqual((r.returncode, set(rows)), (0, {"test_evis_long.Long-1of2", "test_evis_long.Long-2of2"}), r.stdout + r.stderr)
            self.assertEqual(sorted(n for n, _ in ran if n != "set-up"), [f"Long.{t}" for t in ALL_LONG])

    def test_a_part_that_fails(self):
        with folder() as d:
            r, rows, _, kept_ = self.go(d, LONG.replace("def test_written(self): pass", "def test_written(self): self.fail('no')") + MAIN, "--jobs", "4")
            bad = [s for s, x in rows.items() if x["status"] != "ok"]
            self.assertEqual((r.returncode, len(bad), bad[0].split("-")[0]), (1, 1, "test_evis_long.Long"))
            self.assertIn("0 of 1 suites passed", r.stdout)
            self.assertNotIn("test_evis_long.Long.test_written", kept_)

    def test_the_count_is_exact(self):
        """A file that runs fewer tests than it loaded, or more, is a failure."""
        with folder() as d:
            more = "import sys\n" + LONG + "if __name__ == '__main__':\n    unittest.main(argv=[sys.argv[0], *(['Short'] if 'Long.test_written' in sys.argv else []), *sys.argv[1:]])\n"
            r, rows, _, _ = self.go(d, more, "--jobs", "4")
            self.assertEqual((r.returncode, sorted(x["status"] for x in rows.values() if x["status"] != "ok")), (1, ["TOO MANY TESTS (5 for 3)"]), r.stdout)
            fewer = "import sys\n" + LONG + "if __name__ == '__main__':\n    unittest.main(argv=[a for a in sys.argv if a != 'Long.test_written'])\n"
            r, rows, _, _ = self.go(d, fewer, "--jobs", "4")
            self.assertEqual((r.returncode, sorted(x["status"] for x in rows.values() if x["status"] != "ok")), (1, ["LOST TESTS (2 of 3)"]), r.stdout)

    def cut(self, seconds, tests, times=None, suite="test_evis_long", k="Long"):
        return evis_test.parts_of(suite, k, tests, "own tier", {f"{suite}.{k} own tier": seconds, **{f"{suite}.{k}.{t} own tier": s for t, s in (times or {}).items()}})

    def test_how_many_parts(self):
        tests = [f"test_{i:02}" for i in range(12)]
        self.assertEqual([len(self.cut(s, tests) or [1]) for s in (0.0, 119.0, 120.0, 121.0, 200.0, 240.0, 330.0, 394.0, 611.0, 5000.0)], [1, 1, 1, 2, 2, 3, 4, 4, 4, 4])
        self.assertEqual([len(self.cut(394.0, tests[:n]) or [1]) for n in (1, 3, 4, 5)], [1, 1, 4, 4])
        self.assertIsNone(evis_test.parts_of("test_evis_long", "Long", tests, "", {}), "nobody has timed it")
        self.assertIsNone(self.cut(394.0, [*tests, tests[0]]), "two tests with one name cannot be asked for one by one")

    def test_how_they_are_cut(self):
        tests = [f"test_{i:02}" for i in range(11)]
        dealt = self.cut(394.0, tests)
        self.assertEqual(sorted(t for p in dealt for t in p), tests)
        self.assertEqual(sorted(len(p) for p in dealt), [2, 3, 3, 3])
        self.assertEqual(dealt, self.cut(394.0, tests[::-1]), "the order in which they are found does not matter")
        times = dict(zip(tests, (100, 90, 80, 70, 10, 10, 10, 10, 5, 5, 4)))
        sums = [sum(times[t] for t in p) for p in self.cut(394.0, tests, times)]
        self.assertEqual(sum(sums), 394)
        self.assertLessEqual(max(sums), 105)
        some = {t: s for t, s in times.items() if t != "test_01"}
        self.assertEqual(sorted(t for p in self.cut(394.0, tests, some) for t in p), tests, "one that is new is not forgotten")
        self.assertEqual(len(self.cut(183.0, tests[:7], dict(zip(tests, (132.3, 26.8, 19.1, 3.7, .5, .2, .1))))), 2, "one test takes longer than all others together")
        self.assertEqual(len(self.cut(611.0, tests[:7], dict(zip(tests, (400.0, 100.0, 50.0, 3.7, .5, .2, .1))))), 2, "more parts would end no sooner")

    def test_a_class_that_is_mostly_set_up(self):
        """Each part would make that again. And a class that has become quick is not cut for ever because of an old time."""
        tests = [f"test_{i}" for i in range(6)]
        self.assertEqual(len(self.cut(200.0, tests, dict.fromkeys(tests, 17.0))), 2)
        self.assertIsNone(self.cut(200.0, tests, dict.fromkeys(tests, 16.0)))
        self.assertEqual(len(self.cut(200.0, tests, dict.fromkeys(tests[1:], 1.0))), 2, "one test has no time yet, so nobody knows")
        with folder() as d:
            old = {"test_evis_long": 500.0, "test_evis_long.Long": 280.0, **{f"test_evis_long.Long.{t}": 0.1 for t in ALL_LONG}}
            _, rows, ran, kept_ = self.go(d, LONG + MAIN, "--jobs", "4", times=old)
            self.assertEqual((rows["test_evis_long.Long"]["tests"], len({p for n, p in ran if n == "set-up"})), (9, 1))
            self.assertLess(kept_["test_evis_long.Long"], 280.0)

    def test_classes_that_share_a_folder(self):
        """Two parts of a class could empty a folder for each other. So only suites whose folder can be another one, or of which somebody has looked."""
        tests = [f"test_{i}" for i in range(6)]
        for suite, k, parts in (("test_evis_fast_solver", "Pruning", 3), ("test_evis_fast_solver", "Keys", None), ("test_pare_opt_x86_v3_crc", "Lsb64", None), ("test_pare_contract", "Corpus", 3), ("test_evis_blackboard_wiring", "Recognize", None), ("test_evis_new", "A", 3)):
            got = self.cut(280.0, tests, suite=suite, k=k)
            self.assertEqual(got and len(got), parts, (suite, k))
        with folder() as d:
            path = Path(d) / "test_evis_long.py"
            path.write_text(LONG + MAIN)
            before = {"test_evis_long own tier": 500.0, "test_evis_long.Long own tier": 280.0}
            with mock.patch.dict(evis_test.FOLDERS, {"test_evis_long": ({"PLACE": "target/x-{}"}, "")}), mock.patch.object(evis_test, "ROOT", Path(d)):
                _, shards, _ = evis_test.apart([("test_evis_long", path, (), "own tier")], before, {**os.environ, "I_RAN": f"{d}/ran"}, 2)
            places = [s[3]["PLACE"] for s in shards.values()]
            self.assertEqual((len(places), len(set(places))), (5, 5), "one folder for each part")

    def test_how_the_contract_suite_is_asked(self):
        """It takes patterns, it starts all proofs of `Corpus` if it reads that word, and the name of its folder is made from all words."""
        every = evis_test.suites()
        found, _ = evis_test.looked(every["test_pare_contract"], evis_test.environment("fast", 1))
        tests = found["Corpus"]
        self.assertGreater(len(tests), 10)
        for times in ({}, {t: 20.0 for t in tests}, {tests[0]: 300.0}):  # the last one puts all others into one part, as long as its name has room
            parts = self.cut(394.0, tests, times, "test_pare_contract", "Corpus")
            self.assertEqual(sorted(t for p in parts for t in p), sorted(tests))
            for p in parts:
                asked = [evis_test.ASKED_TEST["test_pare_contract"]("Corpus", t) for t in p]
                self.assertLessEqual(len("-".join(asked)), 255)
                self.assertNotIn("corpus", " ".join(asked).lower())
                hit = [f"{k}.{t}" for k, some in found.items() for t in some if any(fnmatch.fnmatchcase(f"__main__.{k}.{t}", a) for a in asked)]
                self.assertEqual(sorted(hit), sorted(f"Corpus.{t}" for t in p), "each pattern is for one test and no other")
        self.assertIsNone(self.cut(394.0, [f"test_{'x' * 40}_{i}" for i in range(40)], None, "test_pare_contract", "Corpus"), "no room in four names")

    def test_the_times_that_unittest_says(self):
        text = "ok\nSlowest test durations\n-----\n12.345s     test_a (__main__.A.test_a)\n0.001s     setUp (__main__.A.test_a)\n0.020s     test_b_2 (__main__.A.test_b_2)\n\n(durations < 0.001s were hidden)\n"
        self.assertEqual(evis_test.each_test(text), {"test_a": 12.345, "test_b_2": 0.02})


class Smoke(unittest.TestCase):
    """A real suite through evis_test.py, with the real way to ask for its tests. The history says that all of its classes took long, so they run in parts."""

    SUITE = "test_evis_e2_adapters"  # 51 quick tests

    def go(self, d, found, note, *argv):
        history = Path(d) / "history.json"
        history.write_text(json.dumps({"fast": {f"{self.SUITE} {note}".strip(): 900.0, **{f"{self.SUITE}.{k} {note}".strip(): 200.0 for k in found}}}))
        r = subprocess.run([sys.executable, "-B", TOOLS / "evis_test.py", "--fast", "--workers", "2", "--jobs", "2", "--suite", self.SUITE, *argv], capture_output=True, text=True, env={**os.environ, "EVIS_TEST_HISTORY": str(history)})
        self.assertEqual(r.returncode, 0, r.stdout[-3000:] + r.stderr[-1000:])
        self.assertIn("1 of 1 suites passed", r.stdout)
        return r.stdout

    def test_a_real_suite(self):
        path = evis_test.suites()[self.SUITE]
        _, note = evis_test.selection(self.SUITE, path, "fast")
        found, _ = evis_test.looked(path, evis_test.environment("fast", 1))
        tests = sum(map(len, found.values()))
        with folder() as d:
            out = self.go(d, found, note)
            shards, seen = map(int, re.search(rf"{self.SUITE} in (\d+) shards \(.*\): (\d+) tests", out).groups())
            self.assertEqual(seen, tests, "all of them, as unittest counts them")
            self.assertEqual(shards, sum(2 if len(t) >= evis_test.SUBSHARD_LEAST else 1 for t in found.values()))
            self.assertGreater(shards, len(found))
            whole = self.go(d, found, note, "--no-shard")
            self.assertNotIn("shards", whole)
            self.assertRegex(whole, rf"(?m)^{self.SUITE} .* {tests}  ok")
        print(f"{self.SUITE}: {tests} tests in {shards} parts, and {tests} in one piece", file=sys.stderr)


# -- workers that hang ------------------------------------------------------------------------------------------------------

def deaf(job):
    """What a solver looks like that does not come back: no alarm reaches it."""
    if job == "hang":
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGALRM})
        time.sleep(60)
    return job, os.getpid()


def native(job):
    """The same without a trick: Python is inside of one long call to C, and the alarm of `limited` has to wait until that is over."""
    if job == "hang":
        return job, census.limited(lambda: hashlib.pbkdf2_hmac("sha256", b"x", b"y", 300_000_000), 0.2)
    return job, os.getpid()


def slow(job):
    """Python, so the alarm ends it."""
    def turn():
        while True:
            pass
    return job, census.limited(turn, 0.3) if job == "slow" else None, os.getpid()


def patient(job):
    """Takes longer than a budget, but Python runs all the time"""
    def turn():
        end = time.monotonic() + job
        while time.monotonic() < end:
            time.sleep(0.01)
        return job
    return census.limited(turn, 20 * census.BUDGET), os.getpid()


def stuck(job):
    """The same, and in the end C does not come back"""
    def turn():
        end = time.monotonic() + job
        while time.monotonic() < end:
            time.sleep(0.01)
        return hashlib.pbkdf2_hmac("sha256", b"x", b"y", 300_000_000)
    return census.limited(turn, 20 * census.BUDGET), os.getpid()


def square(job):
    return job, job * job, os.getpid()


def eats(job):
    global eaten
    eaten = bytearray(os.urandom(1) * (40 << 20))
    return job, job * job, os.getpid()


def lost(job, seconds):
    return job, census.HARD


def alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


class Watchdog(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.dict(os.environ))
        for name in ("EVIS_WORKER_HARD_TIMEOUT_S", "EVIS_WORKER_MAX_RSS_MB", "PARE_WORKERS"):
            os.environ.pop(name, None)
        self.said = self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        census.HANGS.clear()

    def run_(self, *a, **k):
        """(the answers, seconds). Without the time it takes to load everything the first time."""
        list(census.in_processes(square, [1], 1))
        start = time.monotonic()
        return list(census.in_processes(*a, **k)), time.monotonic() - start

    def test_the_limits(self):
        self.assertEqual([census.hard_limit(s) for s in (0, 2, 6, 10, 90, 1350)], [30.0, 30.0, 30.0, 40.0, 240.0, 3390.0])
        os.environ["EVIS_WORKER_HARD_TIMEOUT_S"] = "7.5"
        self.assertEqual(census.hard_limit(1350), 7.5)

    def test_one_that_hangs_among_four_others(self):
        os.environ["EVIS_WORKER_HARD_TIMEOUT_S"] = "2"
        got, seconds = self.run_(deaf, ["a", "hang", "b", "c", "d"], 2, lost=lost)
        self.assertEqual(sorted(j for j, _ in got), ["a", "b", "c", "d", "hang"])
        self.assertEqual([x for j, x in got if j == "hang"], [census.HARD])
        self.assertTrue(all(isinstance(x, int) for j, x in got if j != "hang"))
        (hung,) = census.HANGS
        self.assertEqual(hung["job"], "hang")
        self.assertTrue(2.0 <= hung["seconds"] < 3.0, hung)
        self.assertLess(seconds, 4.0)
        pid = int(re.search(r"worker (\d+) hung on hang and was killed", self.said.getvalue())[1])
        self.assertFalse(alive(pid))
        self.assertNotIn(pid, [x for _, x in got])

    def test_the_only_worker_is_replaced(self):
        os.environ["EVIS_WORKER_HARD_TIMEOUT_S"] = "1"
        got, seconds = self.run_(deaf, ["a", "hang", "b", "hang", "c"], 1, lost=lost)
        self.assertEqual([j for j, _ in got], ["a", "hang", "b", "hang", "c"])
        self.assertEqual(len({x for j, x in got if j != "hang"}), 3, "a new process after each")
        self.assertEqual(len(census.HANGS), 2)
        self.assertLess(seconds, 5.0)

    def test_a_long_call_to_c(self):
        """Nothing is told to ignore the alarm here. The limit comes from `limited`, inside of the job."""
        with mock.patch.object(census, "hard_limit", lambda s: 5 * s):
            got, seconds = self.run_(native, ["a", "hang", "b"], 1, lost=lost)
        self.assertEqual([j for j, _ in got], ["a", "hang", "b"])
        self.assertEqual(got[1], ("hang", census.HARD))
        self.assertTrue(1.0 <= census.HANGS[0]["seconds"] < 1.0 + census.LOOK + 0.5, census.HANGS)  # the parent only sees at its next look that there is a limit
        self.assertLess(seconds, 5.0)

    def test_the_alarm_comes_first(self):
        """Whoever hears it is not killed, says so himself, and goes on with the next job."""
        got, _ = self.run_(slow, ["a", "slow", "b"], 1, lost=lost)
        self.assertEqual([x[:2] for x in got], [("a", None), ("slow", (None, True)), ("b", None)])
        self.assertEqual((len({x[2] for x in got}), census.HANGS), (1, []))

    def test_a_long_search_shows_that_it_is_alive(self):
        """Discovery allows itself SAFETY budgets on the clock. A native call that does not come back in there does not get an hour for that."""
        with mock.patch.multiple(census, BUDGET=0.2, BEAT=0.1, hard_limit=lambda s: 4 * s):
            (((a, late), _), ((b, _), _)), seconds = self.run_(patient, [1.5, 0.1], 1, lost=lost)
            self.assertEqual((a, late, b, census.HANGS), (1.5, False, 0.1, []), "longer than hard_limit(BUDGET), and nobody minds")
            got, seconds = self.run_(stuck, [1.0], 1, lost=lost)
            self.assertEqual(got, [(1.0, census.HARD)])
            self.assertTrue(1.7 <= census.HANGS[0]["seconds"] < 1.9 + census.LOOK + 0.5, census.HANGS)
        self.assertLess(seconds, 4.0 * 20 * 0.2, "the limit of the search as a whole")

    def test_without_an_answer_in_its_place(self):
        """All others get theirs, and then the run stops. Nobody can take that for a complete result."""
        os.environ["EVIS_WORKER_HARD_TIMEOUT_S"] = "1"
        got = []
        with self.assertRaisesRegex(SystemExit, "hard_timeout: no answer for 1 of 4 jobs.*hang"):
            for x in census.in_processes(deaf, ["a", "hang", "b", "c"], 2):
                got.append(x[0])
        self.assertEqual(sorted(got), ["a", "b", "c"])

    def test_a_limit_for_the_whole_job(self):
        """`timeout_s`, as a number or as a function of the job. Without it, and without the variable, what a job does outside of `limited` has no limit."""
        with mock.patch.object(census, "hard_limit", lambda s: 5 * s):
            for limit in (0.2, lambda job: 0.2 if job == "hang" else 50):
                got, seconds = self.run_(deaf, ["a", "hang", "b"], 1, timeout_s=limit, lost=lost)
                self.assertEqual([j for j, _ in got], ["a", "hang", "b"])
                self.assertLess(seconds, 3.0)
        w = object.__new__(census.Worker)
        w.whole, w.pipe, w.until = None, mock.Mock(), mock.Mock()
        w.give("job", 0)
        self.assertEqual((w.end, w.until.value), (float("inf"), 0))

    def test_whoever_takes_his_time_to_read(self):
        """The answers wait in the pipe meanwhile. A worker that has one ready does not hang."""
        os.environ["EVIS_WORKER_HARD_TIMEOUT_S"] = "0.5"
        got = []
        for x in census.in_processes(square, list(range(6)), 3, lost=lost):
            got.append(x[:2])
            time.sleep(0.7)
        self.assertEqual((sorted(got), census.HANGS), ([(i, i * i) for i in range(6)], []))

    def test_nobody_is_left(self):
        """Neither when the caller loses interest nor after a run"""
        for x in census.in_processes(square, list(range(20)), 2):
            break
        me = os.getpid()
        end = time.monotonic() + 5
        while (left := [p for p in Path("/proc").glob("[0-9]*") if alive(p.name) and self.parent(p) == me]) and time.monotonic() < end:
            time.sleep(0.05)
        self.assertEqual([p.name for p in left], [])
        del x

    @staticmethod
    def parent(p):
        try:
            return int((p / "stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError):
            return 0

    def test_too_much_memory(self):
        jobs = list(range(6))
        plenty, _ = self.run_(eats, jobs, 1)
        self.assertEqual(len({p for *_, p in plenty}), 1, "2048 MB are enough")
        os.environ["EVIS_WORKER_MAX_RSS_MB"] = "1"
        little, _ = self.run_(eats, jobs, 1)
        pids = [p for *_, p in little]
        self.assertEqual(len(set(pids)), len(jobs), "a new process for each")
        self.assertEqual([x[:2] for x in little], [x[:2] for x in plenty])
        self.assertEqual((census.HANGS, [p for p in pids if alive(p)]), ([], []))
        self.assertGreater(census.resident(os.getpid()), 1 << 20)
        self.assertEqual(census.resident(2**22 + 1), 0)

    def test_the_memory_of_the_parent_is_no_reason(self):
        """A worker begins with all of it. If that counted, every job would get a process of its own, and nothing would be gained."""
        os.environ["EVIS_WORKER_MAX_RSS_MB"] = str(max(1, census.resident(os.getpid()) // 2**20 - 5))
        with mock.patch.object(census, "resident", lambda pid: 10 << 30):
            got, _ = self.run_(square, list(range(5)), 1)
        self.assertEqual(len({p for *_, p in got}), 1)

    # -- the answers in the place of the missing one

    HANGS_IN = {  # function of LOST: (what it calls first, a job)
        ("pare_opt_hints", "planner", "one_region"): ("census.family", ({"metadata": {"module": "m", "function": "f"}, "kind": "loop"}, {}, None, 1, None, False, False)),
        ("pare_opt_x86", "planner", "plan_region"): ("regions.RegionContract", ({"kind": "loop"}, None, "p", ["scan", "crc"], {})),
        ("pare_opt_parsers", "prefix_xor", "plan_loop"): ("Machine", ({}, "p")),
        ("pare_opt_parsers", "state_skip", "plan_loop"): ("lean", ({}, {}, "p", "h")),
        ("pare_opt_parsers", "subset_scan", "_numbered"): ("one_turn", (4, {})),
        ("pare_contract", "std_summaries", "_enriched_one"): ("_enriched", (4, {})),
        ("pare_clang", "driver", "_one"): ("census.discover_region", None),
    }

    def test_every_function_has_an_answer(self):
        """Each of these functions hangs once, in a real worker, and what its caller gets is what that caller can use."""
        os.environ["EVIS_WORKER_HARD_TIMEOUT_S"] = "0.4"
        contract = mixer()
        self.assertEqual(set(self.HANGS_IN), set(census.LOST))
        got = {}
        for (package, file, name), (inner, job) in self.HANGS_IN.items():
            m = importlib.import_module(f"{package}.{file}")
            fn, (*path, last) = getattr(m, name), inner.split(".")
            with mock.patch.object(functools.reduce(getattr, path, m), last, lambda *a, **k: deaf("hang")):
                (got[package, file, name],), _ = self.run_(fn, [job or (4, contract, {})], 1)
        self.assertEqual(len(census.HANGS), len(census.LOST))
        module, function_, hints, why, seconds = got["pare_opt_hints", "planner", "one_region"]
        self.assertEqual((module, function_, hints, why), ("m", "f", [], {"out of time": True}))
        self.assertGreater(seconds, 0)
        entry, more = got["pare_opt_x86", "planner", "plan_region"]
        self.assertEqual((entry, set(more)), (None, {"scan", "crc"}))
        for file in ("prefix_xor", "state_skip"):
            entry, more = got["pare_opt_parsers", file, "plan_loop"]
            self.assertTrue(entry is None and census.HARD in more, more)
        i, (entry, more) = got["pare_opt_parsers", "subset_scan", "_numbered"]
        self.assertTrue(i == 4 and entry is None and census.HARD in more)
        self.assertEqual(got["pare_contract", "std_summaries", "_enriched_one"], (4, (None, "not checked in time")))
        i, row, (much, law) = got["pare_clang", "driver", "_one"]
        self.assertEqual((i, row["sound"], row["proofs"]), (4, False, []))
        self.assertTrue(isinstance(much, str) and (law is None or isinstance(law, str)))

    def test_the_rows_look_like_the_real_ones(self):
        """The same keys as from the functions themselves, on a real contract, and nothing in them is proved."""
        with folder() as d:
            contract = mixer()
            f = Path(d) / "contracts.jsonl"
            f.write_text(json.dumps(contract) + "\n")
            e = census_entry(contract, f)
            real, stand_in = census.discover_region(contract, {}), census.nothing_known(contract, 3.0)
            self.assertEqual(list(real), list(stand_in))
            self.assertTrue(real["sound"] and real["proofs"])
            self.assertEqual({k: stand_in[k] for k in ("sound", "proofs", "overdue")}, {"sound": False, "proofs": [], "overdue": 1})
            self.assertTrue(stand_in["errors"])
            self.assertEqual({k: real[k] for k in census.described(contract)}, census.described(contract))
            self.assertEqual(type(census.verdict(stand_in)), type(census.verdict(real)))
            self.assertIsNone(census.best_claim(stand_in))
            job = e, {}
            self.assertEqual(set(census.check_one(job)), set(census.check_lost(job, 3.0)))
            self.assertFalse(census.check_lost(job, 3.0)["ok"] or census.check_lost(job, 3.0)["settled"])
            ((key, row),) = census.class_lost([(e, {}, "question", None)], 3.0)
            self.assertEqual((key, row["sound"]), (e, False))

    def test_no_plan_depends_on_more_than_before(self):
        """evis_opt/_context.py follows every text that looks like the name of a module. The names in LOST must not look like that."""
        from evis_opt import _context
        census_, tools = TOOLS / "pare_contract/census.py", TOOLS.resolve()
        named = {f.relative_to(tools).parts[0] for f in _context._named_in(census_.resolve(), tools)}
        self.assertFalse(named & {package for package, *_ in census.LOST} - {"pare_contract"}, named)

    def test_discovery_goes_on_and_keeps_nothing(self):
        """A class of regions whose worker hangs has a row that says so, the others have theirs, and there is nothing of it in the cache."""
        from pare_contract import proof_cache
        with folder() as d:
            os.environ["EVIS_WORKER_HARD_TIMEOUT_S"] = "2.5"
            jobs = []
            for i, k in enumerate((0x9E3779B1, 0x85EBCA6B, 0xC2B2AE35)):
                contract = mixer(k, name=f"f{i}")
                f = Path(d) / f"contracts-{i}.jsonl"
                f.write_text(json.dumps(contract) + "\n")
                jobs.append([(census_entry(contract, f), {}, (f"question {i}",), None)])
            real, ask = census.discover_region, proof_cache.answer

            def discover(c, *a, **k):
                return deaf("hang") if c["metadata"]["function"] == "f1" else real(c, *a, **k)

            def answer(fn, *question, keep=None, **k):
                if not str(question[0]).startswith("question"):
                    return ask(fn, *question, keep=keep, **k)
                row = fn()
                if keep(row):
                    (Path(d) / f"kept-{question[0]}").write_text("")
                return row
            with mock.patch.object(census, "discover_region", discover), mock.patch.object(proof_cache, "answer", answer):
                got, _ = self.run_(census.discover_class, jobs, 1, lost=census.class_lost)
            rows = {e.function: r for some in got for e, r in some}
            self.assertEqual({f: r["sound"] for f, r in rows.items()}, {"f0": True, "f1": False, "f2": True})
            self.assertIn(census.HARD, rows["f1"]["errors"][0])
            self.assertEqual(sorted(p.name for p in Path(d).glob("kept-*")), ["kept-question 0", "kept-question 2"])
            self.assertEqual(len(census.HANGS), 1)
            self.assertTrue(rows["f1"]["errors"] and rows["f1"]["overdue"], "what the other caches ask before they keep a row")


def mixer(k=0x9E3779B1, name="f"):
    import test_evis_infra4_solver_tail as old
    return old.mixer(k, name=name)


def census_entry(contract, file):
    from pare_contract import corpus
    line = Path(file).read_text()
    m = contract["metadata"]
    return corpus.Entry("crate", str(file), 0, len(line), "0" * 64, hashlib.sha256(line.encode()).hexdigest(), contract["kind"], True, False, m["module"], m["region_id"], m["function"], ())


# -- and ----------------------------------------------------------------------------------------------------------------------

class Hygiene(unittest.TestCase):
    OURS = [TOOLS / "evis_bench/dev84_select.py", TOOLS / "evis_test.py", TOOLS / "pare_contract/census.py", Path(__file__)]

    def test_no_blind_split_is_named(self):
        blind = re.compile("|".join(("val" + "[3-9]", "seal" + "ed")), re.I)
        word = "shoot" + "out"
        for f in self.OURS:
            text = f.read_text(encoding="utf-8")
            self.assertIsNone(blind.search(text), f)
            self.assertNotIn(word, text.lower(), f)


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""One run of the front end instead of two (tools/evis_cli/checkpoint.py for rustc, class Once in tools/evis_cli/cc.py for clang).

Everything here is compiled twice by bin/evis, bin/evis-cc or bin/evis-c++: with EVIS_SINGLE_FRONTEND=0, which is the way it was, and with 1. Then all that they leave behind is compared: exit
status, messages, objects, programs, plans, logs, locks, the dependency file, what lies in EVIS_KEEP, and that nothing is left in the folder for temporary files.

The compilers are called through a script that writes down what it was called for. So the tests also know that the fast way was taken, and did not quietly become the slow one.
"""
import contextlib
import fcntl
import functools
import hashlib
import io
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

from evis_cli import cc, checkpoint, driver  # noqa: E402
from evis_opt import plan_schema  # noqa: E402
from evis_test_plugin import evis  # noqa: E402
from pare_clang import driver as old  # noqa: E402

WORK = ROOT / f"target/wc-single-frontend-test/{os.getpid()}"
MODES = ("0", "1")
once = functools.lru_cache(None)


def setUpModule():
    WORK.mkdir(parents=True)


def tearDownModule():
    shutil.rmtree(WORK, ignore_errors=True)


# -- sources ------------------------------------------------------------------------------------------------------------------

CRC_RS = """pub mod sums {
    const fn table() -> [u32; 256] {
        let (mut t, mut i) = ([0u32; 256], 0);
        while i < 256 {
            let (mut c, mut k) = (i as u32, 0);
            while k < 8 { c = if c & 1 != 0 { (c >> 1) ^ 0x82f63b78 } else { c >> 1 }; k += 1; }
            t[i] = c;
            i += 1;
        }
        t
    }
    static TABLE: [u32; 256] = table();
    #[inline(never)]
    pub fn crc(data: &[u8]) -> u32 {
        let mut c = !0u32;
        for &b in data { c = TABLE[((c ^ b as u32) & 255) as usize] ^ (c >> 8); }
        !c
    }
}
"""
# Modules that no plan of the engine `seq` is about. With several codegen units each of them gets its own. The `match` becomes a table whose name LLVM numbers
QUIET_RS = """
pub mod names {
    #[inline(never)]
    pub fn of(x: u32) -> &'static str { match x { 0 => "zero", 1 => "one", 2 => "two", 3 => "three", 4 => "four", 5 => "five", 6 => "six", _ => "many" } }
    #[no_mangle]
    pub extern "C" fn names_len(x: u32) -> usize { of(x).len() }
}
pub mod sorting {
    #[derive(Debug, Clone, PartialEq, PartialOrd)]
    pub struct P { pub x: f64, pub y: f64, pub name: String }
    #[inline(never)]
    pub fn by_norm(v: &mut Vec<P>) { v.sort_by(|a, b| (a.x * a.x + a.y * a.y).partial_cmp(&(b.x * b.x + b.y * b.y)).unwrap()); }
    pub fn mean<T: Into<f64> + Copy>(v: &[T]) -> f64 { v.iter().map(|&x| x.into()).sum::<f64>() / v.len() as f64 }
    pub fn means() -> f64 { mean(&[1.0f32, 2.0]) + mean(&[1u8, 7]) }
}
"""
LIB_RS = CRC_RS + QUIET_RS + """
pub mod words {
    #[inline(never)]
    pub fn longest(text: &str) -> Option<&str> { text.split_whitespace().max_by_key(|w| w.len()) }
    pub fn count(text: &str) -> std::collections::BTreeMap<String, usize> {
        let mut m = std::collections::BTreeMap::new();
        for w in text.split(' ') { *m.entry(w.to_lowercase()).or_default() += 1; }
        m
    }
}
"""
USE_RS = """
fn main() {
    let d: Vec<u8> = (0..5000u32).map(|i| (i * 7 + i / 256) as u8).collect();
    let mut h = 0u64;
    for n in 0..1500 { h = h.wrapping_mul(31) ^ sums::crc(&d[..n]) as u64; }
    let mut v = vec![sorting::P { x: 3.0, y: 4.0, name: "a".into() }, sorting::P { x: 1.0, y: 1.0, name: "b".into() }];
    sorting::by_norm(&mut v);
    println!("{} {h} {:?} {:?} {} {} {v:?}", sums::crc(b"123456789") == 0xe3069283, words::longest("a bcd ef"), words::count("a b A"), names::of(d.len() as u32 % 7), sorting::means());
}
"""
TEST_RS = "\n#[test] fn check() { assert_eq!(sums::crc(b\"123456789\"), 0xe3069283); assert_eq!(names::of(3), \"three\"); }\n"

CRC_C = """#include <stddef.h>
#include <stdint.h>
extern const uint32_t table[256];
const uint32_t table[256] = {%s};
uint32_t crc(uint32_t c, const uint8_t *p, size_t n) {
  for (size_t i = 0; i < n; i++) c = table[(c ^ p[i]) & 255] ^ (c >> 8);
  return c;
}
const char *name(int x) { switch (x) { case 0: return "zero"; case 1: return "one"; case 2: return "two"; case 3: return "three"; case 4: return "four"; default: return "many"; } }
"""
# A store may change a length, so the loop gets a test in front of it (clang_guard), and then a kernel
VIEWS_C = """#include <stddef.h>
#include <stdint.h>
struct view { uint8_t *at; size_t len; };
static const uint8_t digits[16] = {48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 97, 98, 99, 100, 101, 102};
void digit_view(struct view *dst, const struct view *src) {
  for (size_t i = 0; i < dst->len; i++) dst->at[i] = digits[src->at[i] & 15];
}
"""
QUIET_C = """#include <stdio.h>
#include <string.h>
#include "near.h"
static int twice(int x) { return x * KIND; }
int say(const char *s, int n) {
  double a[8] = {0};
  for (int i = 0; i < n; i++) a[i & 7] += s[i] * 0.5;
  return printf("%s %d %g\\n", s, twice(n), a[0] + a[7]) + (int)strlen(s);
}
"""
VECTORS_CPP = """#include <cstddef>
#include <cstdint>
#include <vector>
using bytes = std::vector<uint8_t>;
template <class V> struct Table {
  uint8_t of[16];
  uint8_t operator()(V x) const { return of[x & 15]; }
};
static const Table<uint8_t> digits = {{48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 97, 98, 99, 100, 101, 102}};
void to_digits(uint8_t *__restrict to, const bytes &from) {
  for (std::size_t i = 0; i < from.size(); ++i) to[i] = digits(from[i]);
}
"""
THROWS_CPP = """#include <map>
#include <stdexcept>
#include <string>
struct Base { virtual ~Base() = default; virtual int f(int) const = 0; };
struct Some : Base { int f(int x) const override { if (x > 7) throw std::out_of_range("x"); return x + 1; } };
int use(std::map<std::string, int> &m, int x) {
  Some s;
  try { return m[std::to_string(x)] = s.f(x); } catch (const std::exception &e) { return int(m.size()) - e.what()[0]; }
}
"""


def crc_table():
    out = []
    for c in range(256):
        for _ in range(8):
            c = c >> 1 ^ (0x82F63B78 if c & 1 else 0)
        out.append(c)
    return ",".join(map(str, out))


# -- running and comparing ----------------------------------------------------------------------------------------------------

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fresh(folder):
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    return folder


def environment(**more):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("EVIS_", "PARE_")) and k not in ("RUSTFLAGS", "MAKEFLAGS", "CARGO_MAKEFLAGS", "MFLAGS")}
    env |= {k: v for k, v in os.environ.items() if k in ("EVIS_SLOT_TICKET", "EVIS_SLOT_DIR", "EVIS_CACHE", "EVIS_PROOF_CACHE", "EVIS_CACHE_KEY", "PARE_LLVM_CACHE", "PARE_CLANG_CACHE")}
    return env | {"EVIS_PYTHON": sys.executable, "EVIS_BACKEND": "libevis", "EVIS_ENGINES": "seq", "PYTHONDONTWRITEBYTECODE": "1"} | {k: str(v) for k, v in more.items() if v is not None}


def shell(*command, cwd=None, **env):
    return subprocess.run([str(c) for c in command], cwd=cwd, env=environment(**env), capture_output=True, text=True, stdin=subprocess.DEVNULL)


def kept_answers(folder):
    """What the planners have put into a cache. Its keys depend on everything that can change an answer"""
    return {str(f.relative_to(folder)) for f in (Path(folder) / "artifacts").glob("evis-opt-*/**/*") if f.is_file()}


def plain_names(text):
    """The names of survey files have a process in them"""
    return re.sub(r"-\d+-\d+(-\d+)?\.jsonl$", ".jsonl", text)


def tree(folder, several):
    """{file: what is in it}. There may be several survey files that differ in the number of a thread only, and the order of lines in a log depends on which module was ready first.
    `several` modules: an inline function with a copy in two of them is described by the one that comes first, in both ways of compiling, and what the arbiter says about its
    loops, though not what it decides, comes from there."""
    out = {}
    for f in sorted(p for p in folder.rglob("*") if p.is_file()):
        lines = f.read_bytes().splitlines() if f.suffix in (".jsonl", ".evisprof") else [f.read_bytes()]
        if f.name == "evis_plan.proofs.json":
            if several:
                continue
            lines = [re.sub(rb'"cpu_seconds": *[0-9.e-]+', b"", x) for x in lines]  # of the solvers, measured each time
        if f.name == "evis_plan.json":
            lines = [json.dumps(json.loads(x), sort_keys=True).encode() for x in lines]  # an answer from the cache has its keys in another order than a new one
        if several:
            lines = [re.sub(rb'"module":"[^"]*"', b"", x) for x in lines]
        out.setdefault(plain_names(str(f.relative_to(folder))), []).extend(lines)
    return {k: hashlib.sha256(b"\n".join(sorted(v))).hexdigest() for k, v in out.items()}


def members(archive):
    """[(name, content)] of an .rlib in its order, without the metadata: rustc hashes its options into that"""
    with tempfile.TemporaryDirectory(dir=WORK) as d:
        names = subprocess.run(["ar", "t", str(archive)], capture_output=True, text=True, check=True).stdout.split()
        subprocess.run(["ar", "x", str(archive)], cwd=d, check=True)
        return [(n, None if n == "lib.rmeta" else sha(Path(d) / n)) for n in names]


def lock_of(path):
    """The lock as far as it can be the same: the checksum of an .rlib includes the metadata"""
    lock = json.loads(re.sub(r"/evis-x-[^/]{8}/", "/evis-x/", path.read_text()))  # a folder in EVIS_KEEP has a random name
    if lock["kind"] == "archive":
        lock.pop("sha256")
    for k in ("applied", "skipped"):
        lock[k] = sorted(map(json.dumps, lock[k]))
    return lock


def look(home, keep, tmp, several=True):
    """All that a compilation left behind"""
    out = {"files": sorted(f.name for f in home.iterdir()), "left in TMPDIR": sorted(str(f.relative_to(tmp)) for f in tmp.rglob("*"))}
    out["content"] = {f.name: members(f) if f.suffix == ".rlib" else sha(f) for f in home.iterdir() if f.suffix not in (".rmeta", ".json", ".d")}
    out["dependencies"] = {f.name: f.read_text() for f in home.glob("*.d")}
    out["locks"] = {f.name: lock_of(f) for f in home.glob("*.evis-lock.json")}
    out["audits"] = {f.name: driver.audit(home / json.loads(f.read_text())["file"])[1] for f in home.glob("*.evis-lock.json")}
    if keep and keep.exists():
        out["kept"] = {re.sub(r"^(evis-.+)-[^-]{8}$", r"\1", d.name): {k: v for k, v in tree(d, several).items() if not k.startswith("out/")} for d in keep.iterdir()}
        out["kept outputs"] = [sorted(f.name for f in (d / "out").iterdir()) for d in keep.glob("*/") if (d / "out").exists()]
    return out


@once
def compilers():
    """rustc, clang and clang++ that write down what they are called for, one word per line, in $CALLS"""
    folder = WORK / "bin"
    folder.mkdir(parents=True, exist_ok=True)
    rustc = folder / "rustc"
    rustc.write_text("""#!/bin/sh
case " $* " in
  *" -Zlink-only "*) what=link ;;
  *"/stub.rs "*) what=replay ;;
  *" --crate-name "*) what=full; case " $* " in *" -Zllvm-plugins="*) [ -z "$BREAK_SURVEY" ] || { echo broken on purpose >&2; exit 3; } ;; esac ;;
  *) what= ;;
esac
[ -z "$what" ] || [ -z "$CALLS" ] || echo $what >> "$CALLS"
[ "$what" != replay ] || [ -z "$BREAK_REPLAY" ] || { echo broken on purpose >&2; exit 3; }
[ "$what" != replay ] || [ -z "$HURT_CHECKPOINT" ] || python3 -c 'import os, sys
p = os.environ["EVIS_CHECKPOINT_LOAD"] + os.environ["HURT_CHECKPOINT"]
raw = bytearray(open(p, "rb").read()); raw[len(raw) // 2] ^= 255; open(p, "wb").write(raw)'
exec rustc "$@"
""")
    clang = folder / "clang/clang-23.1.0/bin"
    clang.mkdir(parents=True, exist_ok=True)
    real = Path(cc.clang(False)).parent
    for name in ("clang", "clang++"):
        (clang / name).write_text(f"""#!/bin/sh
case " $* " in
  *" -x ir "*) what=object ;;
  *" -emit-llvm "*) what=front ;;
  *" -c "*) what=whole ;;
  *) what= ;;
esac
[ -z "$what" ] || [ -z "$CALLS" ] || echo $what >> "$CALLS"
[ "$what" != object ] || [ -z "$BREAK_OBJECT" ] || {{ echo broken on purpose >&2; exit 3; }}
exec {real / name} "$@"
""")
        (clang / name).chmod(0o755)
    (clang.parent / ".complete").touch()  # else fetch_clang.sh would download it
    rustc.chmod(0o755)
    return SimpleNamespace(rustc=rustc, clang=folder / "clang")


def calls(path):
    out = {}
    for x in path.read_text().split() if path.exists() else []:
        out[x] = out.get(x, 0) + 1
    return out


class Compare(unittest.TestCase):
    maxDiff = 4000

    @classmethod
    def setUpClass(cls):
        evis()
        cls.names = itertools.count()

    def folder(self):
        return fresh(WORK / f"{type(self).__name__}-{self._testMethodName}-{next(self.names)}")

    def short(self):
        """A folder for TMPDIR. The planners open sockets in it, and those cannot have long names"""
        return Path(self.enterContext(tempfile.TemporaryDirectory(prefix="wcsf-"))) / "t"

    def same(self, a, b, but=()):
        def differ(where, x, y):
            if isinstance(x, dict) and isinstance(y, dict):
                for k in {**x, **y}:
                    yield from differ(f"{where} {k}", x.get(k), y.get(k))
            elif x != y:
                yield where, x, y
        self.assertEqual([x for k in {**a, **b} if k not in but for x in differ(k, a.get(k), b.get(k))], [], "EVIS_SINGLE_FRONTEND=0 and 1 do not agree")


# -- rustc --------------------------------------------------------------------------------------------------------------------

PLAIN = ["-Copt-level=3", "-Cembed-bitcode=no", "-Ctarget-cpu=native"]


class Rust(Compare):
    def compile(self, source, *args, modes=MODES, main="x.rs", **env):
        """[what each mode left behind], from the same folders, one after the other. The mode `plain` is rustc alone"""
        d, out, short = self.folder(), [], self.short()
        if isinstance(source, str):
            (d / main).write_text(source)
            source = d / main
        for mode in modes:
            home, tmp, kept = fresh(d / "home"), fresh(short), d / "keep"
            shutil.rmtree(kept, ignore_errors=True)
            (d / "calls").unlink(missing_ok=True)
            r = shell(ROOT / "bin/evis", compilers().rustc, *(() if "--crate-name" in args else ("--crate-name", "x")), *(() if any(a.startswith("--edition") for a in args) else ("--edition=2021",)), *PLAIN, source, "--out-dir", home, *args, cwd=d,
                      **{"EVIS_SINGLE_FRONTEND": mode, "TMPDIR": tmp, "CALLS": d / "calls", "EVIS_KEEP": kept, **env, **({"EVIS_BACKEND": "off"} if mode == "plain" else {})})
            out.append({"exit": r.returncode, "stdout": r.stdout, "stderr": sorted(r.stderr.splitlines()), **look(home, kept, tmp, "-Ccodegen-units=1" not in args)})
            out[-1]["answers"] = kept_answers(env["EVIS_PROOF_CACHE"]) if "EVIS_PROOF_CACHE" in env else None
            out[-1]["program"] = [shell(home / f).stdout for f in out[-1]["files"] if f == "x"]
            self.calls = {**getattr(self, "calls", {}), mode: calls(d / "calls")}
            self.home = home
        return out

    def both(self, source, *args, ok=True, but=(), **env):
        a, b = self.compile(source, *args, **env)
        if ok:
            self.assertEqual((a["exit"], a["stderr"]), (0, []))
            self.assertTrue(all(x == [] for x in b["audits"].values()))
        self.same(a, b, but)
        self.assertEqual(a["left in TMPDIR"], [])
        return b

    def lowered(self, got, count=1):
        lock, = got["locks"].values()
        self.assertEqual([json.loads(x)["kind"] for x in lock["applied"]].count("seq_crc32c"), count)
        self.assertEqual(plan_schema.verify_plan(lock["plan"]), (True, []))

    def fast(self, units=16):
        """The front end ran once, and not every module was compiled again"""
        x = dict(self.calls["1"])
        self.assertIn(x.pop("replay", 0), range(1, max(2, units)))
        self.assertEqual(x, {"full": 1, "link": 2})

    def test_library(self):
        for units in (1, 4, 16):
            with self.subTest(units=units):
                got = self.both(LIB_RS, "--crate-type=lib", "--emit=dep-info,metadata,link", f"-Ccodegen-units={units}")
                self.lowered(got)
                self.assertEqual(self.calls["0"], {"full": 2})
                self.fast(units)
                self.assertEqual(got["files"], ["libx.rlib", "libx.rlib.evis-lock.json", "libx.rmeta", "x.d"])
                self.assertGreater(len([n for n, _ in got["content"]["libx.rlib"] if n.endswith(".o")]), units > 1)

    def test_both_ways_share_what_is_proved(self):
        got = self.compile(LIB_RS, "--crate-type=lib", "--emit=metadata,link", "-Ccodegen-units=1", modes=(*MODES, None), EVIS_PROOF_CACHE=fresh(self.folder() / "proofs"))
        self.assertTrue(got[0]["answers"])
        self.assertEqual([x["answers"] for x in got], [got[0]["answers"]] * 3)

    def test_program(self):
        for units in (1, 4):
            with self.subTest(units=units):
                got = self.both(LIB_RS + USE_RS, "--crate-type=bin", "--emit=dep-info,link", f"-Ccodegen-units={units}")
                self.lowered(got)
                self.assertTrue(got["program"][0].startswith("true "))
                self.fast(units)

    def test_harness_of_cargo_test(self):
        got = self.both(LIB_RS + TEST_RS, "--test", "--emit=dep-info,link", "-Ccodegen-units=4", "-Cextra-filename=-0a1b")
        self.lowered(got)
        self.assertIn("x-0a1b", got["files"])
        self.assertIn("test result: ok. 1 passed", shell(self.home / "x-0a1b").stdout)
        self.fast(4)

    def test_several_kinds_at_once(self):
        for kinds in ("rlib,cdylib", "lib,staticlib", "rlib,cdylib,staticlib"):
            with self.subTest(kinds=kinds):
                got = self.both(LIB_RS, f"--crate-type={kinds}", "--emit=dep-info,metadata,link", "-Ccodegen-units=4")
                self.assertTrue(got["locks"])
                self.fast(4)

    def test_library_with_native_code_inside(self):
        d = self.folder()
        (d / "n.c").write_text("int native(int x) { return x * 3; }\n")
        subprocess.run([cc.clang(False), "-O2", "-fPIC", "-c", d / "n.c", "-o", d / "n.o"], check=True)
        subprocess.run(["ar", "rcs", d / "libn.a", d / "n.o"], check=True)
        text = LIB_RS + '#[link(name = "n", kind = "static")] extern "C" { fn native(x: i32) -> i32; }\npub fn thrice(x: i32) -> i32 { unsafe { native(x) } }\n'
        got = self.both(text, "--crate-type=lib", "--emit=dep-info,metadata,link", "-L", f"native={d}")
        self.lowered(got)
        self.assertIn("n.o", " ".join(n for n, _ in got["content"]["libx.rlib"]))
        self.assertEqual(self.calls["1"]["full"], 1)

    def test_without_a_plan(self):
        """The program is the one of plain rustc, and rustc ran once"""
        for kind in ("lib", "bin"):
            with self.subTest(kind=kind):
                text = QUIET_RS + ("fn main() { println!(\"{}\", names::of(2)); }\n" if kind == "bin" else "")
                a, b, plain = self.compile(text, f"--crate-type={kind}", "--emit=dep-info,metadata,link" if kind == "lib" else "--emit=dep-info,link", "-Ccodegen-units=4", modes=(*MODES, "plain"))
                self.same(a, b)
                self.assertEqual((a["exit"], a["stderr"], a["locks"]), (0, [], {}))
                self.assertEqual((self.calls["0"], self.calls["1"]), ({"full": 1}, {"full": 1, "link": 1}))
                if kind == "bin":  # in an object the survey can give a label another number, see `touched`
                    self.assertEqual((b["content"], b["program"]), (plain["content"], plain["program"]))

    def test_other_options(self):
        for more in (["-Cdebuginfo=2"], ["-Cpanic=abort"], ["-Copt-level=2", "-Cdebuginfo=line-tables-only"], ["-Cno-vectorize-loops", "-Coverflow-checks=yes"], ["-Crelocation-model=static", "-Cforce-frame-pointers=yes"],
                     ["-Cllvm-args=-align-all-functions=5"], ["-Clto=off", "-Ccodegen-units=4"], ["--cfg", "mine", "-Wunused", "-Cstrip=debuginfo"]):
            with self.subTest(more=more):
                got = self.both(LIB_RS + USE_RS, "--crate-type=bin", "--emit=dep-info,link", *more)
                self.lowered(got)
                self.fast()

    def test_link_time_optimization_goes_the_classic_way(self):
        for lto in ("fat", "thin"):
            with self.subTest(lto=lto):
                self.both(LIB_RS + USE_RS, "--crate-type=bin", "--emit=dep-info,link", f"-Clto={lto}", "-Cembed-bitcode=yes")
                self.assertEqual(self.calls["0"], self.calls["1"])
                self.assertNotIn("replay", self.calls["1"])

    def test_no_builtins_is_no_replay(self):
        """The option belongs to the code generator, and a crate with nothing in it does not have it. So all of the crate is compiled again, and nothing is lost."""
        text = "#![no_builtins]\n" + LIB_RS
        a, b = self.compile(text, "--crate-type=lib", "--emit=dep-info,metadata,link", "-Ccodegen-units=4")
        self.assertEqual(self.calls["1"].get("replay", 0), 0)
        self.assertTrue(a["locks"] == {} or self.calls["1"]["full"] == 2)
        self.same(a, b, but=("stderr",))

    def test_broken_replays_become_a_second_pass(self):
        for how in ({"BREAK_REPLAY": 1}, {"HURT_CHECKPOINT": ".bc"}, {"HURT_CHECKPOINT": ".json"}, {"HURT_CHECKPOINT": ".intrinsics.bc"}):
            with self.subTest(how=how):
                a, b = self.compile(LIB_RS + USE_RS, "--crate-type=bin", "--emit=dep-info,link", "-Ccodegen-units=4", **how)
                self.lowered(b)
                self.assertEqual((self.calls["1"]["full"], self.calls["1"]["link"], len(b["stderr"])), (2, 2, 1))
                self.assertIn("a full second pass, because", b["stderr"][0])
                self.same(a, b, but=("stderr",))

    def test_broken_survey(self):
        """Plain rustc has the last word, with strict and without"""
        for strict in ("0", "1"):
            with self.subTest(strict=strict):
                a, b = self.compile(LIB_RS, "--crate-type=lib", "--emit=dep-info,metadata,link", BREAK_SURVEY=1, EVIS_STRICT=strict)
                self.assertEqual((a["exit"], b["exit"]), (int(strict), int(strict)))
                self.assertIn("the survey failed", " ".join(b["stderr"]))
                self.same(a, b)

    def test_errors_in_the_program(self):
        for text, more in (("fn main() { x }", ()), ("fn main() { let y = 3; }\n#[deny(warnings)] fn unused() {}", ()), ('extern "C" { fn nowhere(); }\nfn main() { unsafe { nowhere() } }', ("--error-format=json", "--json=artifacts"))):
            with self.subTest(text=text):
                a, b, plain = self.compile(text, "--crate-type=bin", "--emit=dep-info,link", *more, modes=(*MODES, "plain"))
                strange = lambda x: [re.sub(r"rustc\w{6}|x\.\w+-cgu|[\w.]+\.rcgu\.o|\(\+0x\w+\)", "_", y) for y in x]  # noqa: E731  (the linker is called with a folder that rustc invents)
                self.assertEqual((a["exit"], b["exit"], plain["exit"]), (1, 1, 1))
                self.assertEqual(len(plain["stderr"]), len(b["stderr"]))
                if "nowhere" in text:
                    self.assertIn("undefined symbol: nowhere", " ".join(b["stderr"]))
                else:
                    self.assertEqual(strange(plain["stderr"]), strange(b["stderr"]))
                self.assertEqual((a["files"], b["left in TMPDIR"]), (b["files"], []))

    def test_warnings_and_artifacts_come_once(self):
        got = self.both("fn unused() {}\n" + LIB_RS, "--crate-type=lib", "--emit=dep-info,metadata,link", "--error-format=json", "--json=artifacts,diagnostic-rendered-ansi", ok=False)
        self.assertEqual(got["exit"], 0)
        said = [json.loads(x) for x in got["stderr"]]
        self.assertEqual(sorted(x["emit"] for x in said if "emit" in x), ["dep-info", "link", "metadata"])
        self.assertEqual(sum("never used" in x.get("message", "") for x in said), 1)

    def test_cargo(self):
        """Libraries and a program, side by side under the jobserver of Cargo, and the second build has nothing to do"""
        d, seen = self.folder(), []
        package(d, {"src/main.rs": "use sumlib::*;\nuse extra::twice;\n" + USE_RS.replace("println!(", "println!(\"{}\", twice(4)); println!("), "sumlib/src/lib.rs": LIB_RS, "extra/src/lib.rs": "pub fn twice(x: u32) -> u32 { sumlib::sums::crc(&x.to_le_bytes()) }\n",
                    "sumlib/Cargo.toml": '[package]\nname = "sumlib"\nversion = "0.1.0"\nedition = "2021"\n', "extra/Cargo.toml": '[package]\nname = "extra"\nversion = "0.1.0"\nedition = "2021"\n[dependencies]\nsumlib = { path = "../sumlib" }\n'},
                '[dependencies]\nsumlib = { path = "sumlib" }\nextra = { path = "extra" }\n')
        for mode in MODES:
            target, tmp = fresh(d / "target"), fresh(d / "tmp")
            r = shell("cargo", "build", "--release", "--offline", "-j2", cwd=d, RUSTC=compilers().rustc, RUSTC_WRAPPER=ROOT / "bin/evis", RUSTFLAGS="-Ctarget-cpu=native", EVIS_SINGLE_FRONTEND=mode, EVIS_STRICT=1, TMPDIR=tmp,
                      CARGO_TARGET_DIR=target)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertNotIn("jobserver", r.stderr)
            self.assertEqual([x for x in tmp.iterdir()], [])
            lib, = target.rglob("libsumlib-*.rlib")
            self.assertEqual(driver.audit(lib)[1], [])
            seen.append((sha(target / "release/app"), shell(target / "release/app").stdout, members(lib), sorted(str(f.relative_to(target)) for f in target.rglob("*") if f.is_file())))
            again = shell("cargo", "build", "--release", "--offline", cwd=d, RUSTC=compilers().rustc, RUSTC_WRAPPER=ROOT / "bin/evis", RUSTFLAGS="-Ctarget-cpu=native", EVIS_SINGLE_FRONTEND=mode, EVIS_STRICT=1, CARGO_TARGET_DIR=target)
            self.assertNotIn("Compiling", again.stderr)
        self.assertEqual(*seen)
        self.assertIn("true ", seen[0][1])

    def test_planners_that_fail(self):
        """Whatever goes wrong after pass 1: the file of plain rustc is there, complete, and EVIS_STRICT=1 makes it an error"""
        def none(back, work):
            raise driver.Failed("no plan on purpose")

        def crash(back, work):
            raise ValueError("on purpose")
        d = self.folder()
        (d / "x.rs").write_text(LIB_RS)
        for plan, strict in ((none, "0"), (none, "1"), (crash, "0"), (crash, "1")):
            seen = []
            for mode in (*MODES, "plain"):
                home, tmp = fresh(d / "home"), fresh(d / "tmp")
                args = ["--crate-name", "x", "--edition=2021", *PLAIN, str(d / "x.rs"), "--out-dir", str(home), "--crate-type=lib", "--emit=dep-info,metadata,link", "-Ccodegen-units=4"]
                with mock.patch.dict(os.environ, environment(EVIS_SINGLE_FRONTEND=mode, EVIS_STRICT=strict, TMPDIR=tmp), clear=True), mock.patch.object(tempfile, "tempdir", None), quiet() as said:
                    status = subprocess.run(["rustc", *args]).returncode if mode == "plain" else driver.two_pass("rustc", args, driver.backend(), make_plan=plan)
                    said.seek(0)
                    said = said.read().decode()
                self.assertEqual(status, int(strict) if mode != "plain" else 0, said)
                if mode != "plain":
                    self.assertIn("on purpose", said)
                seen.append((sorted(f.name for f in home.iterdir()), members(home / "libx.rlib")))
                if mode != "plain":
                    self.assertEqual(list(tmp.iterdir()), [])
            self.assertEqual(seen[0], seen[1])
            self.assertEqual(seen[1], seen[2])

    @unittest.skipUnless(list(Path.home().glob(".cargo/registry/src/*/seahash-4.1.0")), "seahash, adler2 and csv-core are not in Cargo's registry on this machine")
    def test_crates_from_the_registry(self):
        """With all engines, so also with hints and the veto for the SLP pass, which are about modules and about functions that no entry names"""
        plans = 0
        for name, crate, edition in (("adler2-2.0.1", "adler2", 2021), ("seahash-4.1.0", "seahash", 2015), ("csv-core-0.1.13", "csv_core", 2021)):
            source, = Path.home().glob(f".cargo/registry/src/*/{name}/src/lib.rs")
            for units in (1, 16):
                with self.subTest(crate=crate, units=units):
                    more = ["--extern", f"memchr={self.memchr()}"] if crate == "csv_core" else []
                    got = self.both(source, "--crate-name", crate, f"--edition={edition}", "--crate-type=lib", "--emit=dep-info,metadata,link", "--cap-lints=allow", f"-Ccodegen-units={units}", *more, EVIS_ENGINES="all", EVIS_WORKERS=2)
                    plans += bool(got["locks"])
                    self.assertEqual(self.calls["1"]["full"], 1)
        self.assertGreater(plans, 2)

    @once
    def memchr(self):
        source, = Path.home().glob(".cargo/registry/src/*/memchr-2.8.0/src/lib.rs")
        d = fresh(WORK / "memchr")
        subprocess.run(["rustc", "--crate-name", "memchr", "--edition=2021", source, "--crate-type=lib", "--emit=metadata,link", "-O", "--cap-lints=allow", "--out-dir", d, "--cfg", 'feature="alloc"', "--cfg", 'feature="std"'], check=True)
        return d / "libmemchr.rlib"


@contextlib.contextmanager
def quiet():
    """Nothing of the processes in here on the terminal"""
    sys.stderr.flush()
    kept = os.dup(2)
    with tempfile.TemporaryFile() as f:
        os.dup2(f.fileno(), 2)
        try:
            with contextlib.redirect_stderr(io.TextIOWrapper(io.FileIO(os.dup(f.fileno()), "w"), write_through=True)):
                yield f
        finally:
            os.dup2(kept, 2)
            os.close(kept)


def package(folder, files, extra=""):
    for name, text in {"Cargo.toml": f'[package]\nname = "app"\nversion = "0.1.0"\nedition = "2021"\n[workspace]\n{extra}', **files}.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text)


# -- clang --------------------------------------------------------------------------------------------------------------------

# bin/evis-cc with the same names for temporary folders each time. With EVIS_KEEP such a name is in the module, and so in the hash of the module that a plan with a guard has
STEADY = """import runpy, sys, tempfile
tempfile._get_candidate_names = lambda: iter([f"{i:08}" for i in range(9999)])
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")"""
FLAGS = ["-O3", "-mavx2", "-mbmi", "-mbmi2", "-msse4.2", "-fPIC"]


class C(Compare):
    def compile(self, text, *args, suffix=".c", modes=MODES, keep=False, given=None, out="x.o", **env):
        """[what each mode left behind]. `given`: how the source is called on the command line, from its folder"""
        d, got, short = self.folder(), [], self.short()
        source = d / f"x{suffix}"
        source.write_text(text)
        (d / "near.h").write_text("#define KIND 2\n#define WHERE __FILE__\n")
        for mode in modes:
            home, tmp, kept = fresh(d / "home"), fresh(short), d / "keep"
            shutil.rmtree(kept, ignore_errors=True)
            (d / "calls").unlink(missing_ok=True)
            command = [cc.clang(suffix != ".c")] if mode == "clang" else [sys.executable, "-c", STEADY, ROOT / "bin" / ("evis-cc" if suffix == ".c" else "evis-c++")]
            r = shell(*command, *FLAGS, *args, "-c", given or source, "-o", home / out if given is None else f"home/{out}", cwd=d,
                      **{"TMPDIR": tmp, "CALLS": d / "calls", "PARE_CLANG_CACHE": compilers().clang, "EVIS_KEEP": kept if keep else None, "EVIS_WORKERS": 2, "EVIS_SINGLE_FRONTEND": mode, **env})
            got.append({"exit": r.returncode, "stdout": r.stdout, "stderr": r.stderr, **look(home, kept, tmp, False)})
            got[-1]["answers"] = kept_answers(env["EVIS_PROOF_CACHE"]) if "EVIS_PROOF_CACHE" in env else None
            self.calls = {**getattr(self, "calls", {}), mode: calls(d / "calls")}
        return got

    def three(self, text, *args, changed=False, front=None, **env):
        """Both modes and clang alone. `front`: what clang was called for, if once is not enough"""
        a, b, clang = self.compile(text, *args, modes=(*MODES, "clang"), **env)
        self.same(a, b)
        self.assertEqual((b["left in TMPDIR"], bool(b["locks"]), b["exit"]), ([], changed, 0))
        self.assertEqual((b["stderr"], b["dependencies"]), (clang["stderr"], clang["dependencies"]))
        if changed:
            self.assertEqual(list(b["audits"].values()), [[]])
            self.assertNotEqual(b["content"], clang["content"])
        else:
            self.assertEqual((b["content"], b["files"]), (clang["content"], clang["files"]))
        self.assertEqual(self.calls["0"], {"whole": 1, "front": 1})
        self.assertEqual({k: v for k, v in self.calls["1"].items() if k != "object"}, front or {"front": 1})
        return b

    def kinds(self, got):
        lock, = got["locks"].values()
        self.assertEqual(plan_schema.verify_plan(lock["plan"]), (True, []))
        return {json.loads(x)["kind"] for x in lock["applied"] if "kind" in json.loads(x)}, [k for k, v in lock["plan"].items() if k.startswith("stage") and v]

    def test_files_that_change(self):
        for hook in ("optimizer_early", "vectorizer_start"):
            for workers in (1, 2):
                with self.subTest(hook=hook, workers=workers):
                    got = self.three(CRC_C % crc_table(), "-MD", changed=True, EVIS_PIPELINE_HOOK=hook, EVIS_WORKERS=workers)
                    self.assertEqual(self.kinds(got), ({"seq_crc32c"}, ["stage2_lowering"]))

    def test_guards(self):
        for hook in ("optimizer_early", "vectorizer_start"):
            with self.subTest(hook=hook):
                got = self.three(VIEWS_C, "-MMD", changed=True, EVIS_PIPELINE_HOOK=hook, EVIS_ENGINES="all")
                self.assertIn("stage0_clang_guards", self.kinds(got)[1])

    def test_both_ways_share_what_is_proved(self):
        got = self.compile(VIEWS_C, modes=(*MODES, None), EVIS_PROOF_CACHE=fresh(self.folder() / "proofs"), EVIS_ENGINES="clang_guard", EVIS_PIPELINE_HOOK="optimizer_early")
        self.assertTrue(any("evis-opt-guard" in x for x in got[0]["answers"]))
        self.assertEqual([x["answers"] for x in got], [got[0]["answers"]] * 3)

    def test_files_that_stay(self):
        for workers in (1, 2):
            for text, more in ((QUIET_C, {}), (THROWS_CPP, {"suffix": ".cpp"}), (QUIET_C, {"EVIS_PIPELINE_HOOK": "vectorizer_start"}), (THROWS_CPP, {"suffix": ".cpp", "EVIS_PIPELINE_HOOK": "optimizer_early"})):
                with self.subTest(workers=workers, more=more):
                    self.three(text, "-MD", EVIS_WORKERS=workers, **more)
                    self.assertEqual(self.calls["1"], {"front": 1, "object": 1})

    def test_cpp_that_changes(self):
        got = self.three(VECTORS_CPP, "-MD", suffix=".cpp", changed=True, EVIS_ENGINES="all")
        self.assertTrue(self.kinds(got)[0])

    def test_keep(self):
        for text, more in ((QUIET_C, {}), (VIEWS_C, {"EVIS_ENGINES": "all"}), (THROWS_CPP, {"suffix": ".cpp"}), (CRC_C % crc_table(), {})):
            with self.subTest(text=text[-60:]):
                a, b = self.compile(text, keep=True, **more)
                self.same(a, b)  # with the names and the content of all that was kept
                kept, = b["kept"].values()
                self.assertIn("raw.ll", kept)
                self.assertEqual("won.ll" in kept, bool(b["locks"]))

    def test_dependency_files(self):
        for args in (["-MD"], ["-MMD"], ["-MD", "-MF", "home/other.d"], ["-MD", "-MFhome/other.d", "-MT", "some target"], ["-MMD", "-MQ", "a$b", "-MP"], ["-MD", "-MP", "-MF", "home/other.d", "-MQx y"], ["-Wp,-MD,home/other.d"]):
            for given in (None, "x.c"):
                with self.subTest(args=args, given=given):
                    a, b, clang = self.compile(QUIET_C, *args, modes=(*MODES, "clang"), given=given)
                    self.assertEqual((a["exit"], a["dependencies"], a["files"]), (0, clang["dependencies"], clang["files"]))
                    self.same(a, b)
                    self.assertTrue(b["dependencies"])

    def test_warnings(self):
        text = "static int unused(void) { return 1; }\n" + QUIET_C
        for given in (None, "x.c"):
            with self.subTest(given=given):
                got = self.three(text, "-Wall", given=given)
                self.assertEqual(got["stderr"].count("-Wunused-function"), 1)
                self.assertIn(f"{given or '/x.c'}:1:12", got["stderr"])

    def test_errors(self):
        for text, args in (("int f(void) { return x; }\n", []), ("static int unused(void) { return 1; }\n", ["-Wall", "-Werror"]), ("#include \"nowhere.h\"\n", ["-MD"])):
            with self.subTest(text=text):
                a, b, clang = self.compile(text, *args, modes=(*MODES, "clang"))
                self.assertEqual((a["exit"], a["stderr"], a["files"]), (clang["exit"], clang["stderr"], clang["files"]))
                self.assertNotEqual(a["exit"], 0)
                self.same(a, b)

    def test_what_the_code_generator_says(self):
        """Messages about the finished code need all of clang, and it still says them once"""
        text = '__attribute__((warning("not this one"))) void old_call(void);\nvoid f(int x) { if (x) old_call(); }\n'
        got = self.three(text, front={"front": 1, "whole": 1})
        self.assertEqual(got["stderr"].count("not this one"), 1)
        self.three("void g(char *);\nvoid f(void) { char a[4000]; g(a); }\n", "-Wframe-larger-than=1000", front={"front": 1, "whole": 1})

    def test_names_in_the_code(self):
        """__FILE__ with a relative name, and names that LLVM writes in another way"""
        classic, late = {"front": 1, "whole": 1}, {"front": 2, "whole": 1}  # it can be seen in the source, or only in what the front end makes of it
        self.three('const char *where(void) { return __FILE__; }\n', given="x.c", front=classic)
        self.three('#include "near.h"\nconst char *where(void) { return WHERE; }\n', given="x.c", front=late)
        self.three('#include <assert.h>\nint f(int x) { assert(x); return x; }\n', given="x.c", front=classic)
        self.three('#include <assert.h>\nint f(int x) { assert(x); return x; }\n', "-DNDEBUG", given="x.c")
        self.three('const char *where(void) { return __FILE__; }\n')
        self.three(QUIET_C, given="./x.c")

    def test_object_from_ir_that_breaks(self):
        got = self.three(QUIET_C, front={"front": 1, "whole": 1}, BREAK_OBJECT=1)
        self.assertEqual(self.calls["1"], {"front": 1, "object": 1, "whole": 1})
        self.assertEqual(got["stderr"], "")

    def test_other_ways_to_clang(self):
        for args in (["-MJ", "home/x.json"], ["-O1"], ["-flto"], ["-g3"], ["-fsanitize=undefined"]):
            with self.subTest(args=args):
                a, b, clang = self.compile(QUIET_C, *args, modes=(*MODES, "clang"))
                self.same(a, b)
                self.assertEqual((a["exit"], b["content"], b["files"]), (0, clang["content"], clang["files"]))

    def test_planners_that_fail(self):
        """The object of clang is there in any case, and EVIS_STRICT=1 makes it an error"""
        d = self.folder()
        (d / "x.c").write_text(CRC_C % crc_table())
        subprocess.run([cc.clang(False), *FLAGS, "-c", d / "x.c", "-o", d / "clang.o"], check=True)
        for strict in "01":
            for e in (driver.Failed("on purpose"), ValueError("on purpose")):
                for mode in MODES:
                    with self.subTest(strict=strict, e=e, mode=mode):
                        tmp = fresh(d / "tmp")
                        (d / "x.o").unlink(missing_ok=True)
                        with mock.patch.dict(os.environ, environment(EVIS_SINGLE_FRONTEND=mode, EVIS_STRICT=strict, TMPDIR=tmp), clear=True), mock.patch.object(tempfile, "tempdir", None), \
                                mock.patch.object(driver.Libevis, "candidates", side_effect=e), quiet():
                            status = cc.main([*FLAGS, "-c", str(d / "x.c"), "-o", str(d / "x.o")])
                        self.assertEqual((status, sha(d / "x.o"), list(tmp.iterdir())), (int(strict), sha(d / "clang.o"), []))
                        self.assertEqual(sorted(f.name for f in d.iterdir()), ["clang.o", "tmp", "x.c", "x.o"])

    def test_untouched_programs_of_the_benchmark(self):
        """Some files of train_cc, C and C++, with the flags of the benchmark"""
        from evis_bench import train_cc
        rows, done = json.loads(train_cc.MANIFEST.read_text())["workloads"], 0
        for name, row in rows.items():
            with contextlib.suppress(FileNotFoundError, KeyError):
                cxx, args, _ = train_cc.vf.cc_commands(name, row, "wall", WORK, train_cc.SOURCES)[0]
                source = Path(args[-3])
                if row.get("generated") or not source.exists() or source.stat().st_size > 150_000:
                    continue
                with self.subTest(name=name):
                    seen = []
                    for mode in MODES:
                        home, tmp = fresh(WORK / "bench"), fresh(WORK / "bench-tmp")
                        r = shell(ROOT / "bin" / ("evis-c++" if cxx else "evis-cc"), *args[:-1], home / "x.o", "-MD", cwd=home, TMPDIR=tmp, EVIS_SINGLE_FRONTEND=mode)
                        seen.append({"exit": r.returncode, "stderr": r.stderr, **look(home, None, tmp)})
                    self.same(*seen)
                    self.assertEqual((seen[1]["exit"], seen[1]["left in TMPDIR"], [x for x in seen[1]["audits"].values() if x]), (0, [], []))
                    done += 1
        if not done:
            self.skipTest("the sources of train_cc are not on this machine")


# -- without a compiler -------------------------------------------------------------------------------------------------------

BASE = ["--crate-name", "x", "--edition=2021", "/s/lib.rs", "--error-format=json", "--json=artifacts", "--crate-type", "lib", "--emit=dep-info,metadata,link", "-C", "opt-level=3", "-C", "embed-bitcode=no", "-C", "metadata=1",
        "-C", "extra-filename=-1", "--out-dir", "/o", "-L", "dependency=/o", "--extern", "a=/o/liba.rmeta", "--cap-lints", "allow"]


class Rules(unittest.TestCase):
    def test_which_commands(self):
        self.assertIsNone(checkpoint.unfit(BASE))
        for more in (["-Ctarget-cpu=native"], ["--codegen", "codegen-units=1"], ["-Clto=off"], ["-C", "lto=no"], ["-g"], ["-lz"], ["-Zunstable-options"], ["--test"], ["-Cllvm-args=-unroll-threshold=9"], ["--check-cfg=cfg(a)"], ["-Dwarnings"]):
            with self.subTest(more=more):
                self.assertIsNone(checkpoint.unfit([*BASE, *more]))
        for more in (["-Clto=fat"], ["-Clto"], ["-Clto=thin"], ["-Cembed-bitcode=yes"], ["-Cembed-bitcode"], ["-Csave-temps"], ["-Cincremental=/i"], ["-Cprofile-use=/p"], ["-Cinstrument-coverage"], ["-Clinker-plugin-lto"],
                     ["-Cremark=all"], ["-Cpasses=x"], ["-Csplit-debuginfo=packed"], ["-Zsanitizer=address"], ["-Z", "thinlto=no"], ["-Cllvm-args=-stats"], ["-Cllvm-args=-opt-bisect-limit=3"], ["--emit=asm"], ["--emit=link=/p"], ["-o", "/p"],
                     ["--crate-type=dylib"], ["--crate-type=proc-macro"], ["/s/second.rs"], ["--out-dir=/p"], ["--new-option"], ["-Cnew-option=1"], ["@file"]):
            with self.subTest(more=more):
                self.assertIsNotNone(checkpoint.unfit([*BASE, *more]))
        self.assertIsNotNone(checkpoint.unfit([a for a in BASE if a not in ("--out-dir", "/o")]))
        self.assertIsNotNone(checkpoint.unfit(["o" if a == "/o" else a for a in BASE]))
        self.assertIsNotNone(checkpoint.unfit([a for a in BASE if a != "embed-bitcode=no"][:-1] + ["-Copt-level=3"]))  # then rustc puts bitcode in

    def test_switch(self):
        back = object.__new__(driver.Libevis)
        with mock.patch.dict(os.environ, {"EVIS_SINGLE_FRONTEND": "0"}):
            self.assertIsNone(checkpoint.fit("rustc", BASE, back))
        with mock.patch.object(checkpoint, "helper", side_effect=checkpoint.Lost("no compiler")):
            self.assertIsNone(checkpoint.fit("rustc", BASE, back))
        self.assertIsNone(checkpoint.fit("rustc", BASE, SimpleNamespace(so=Path("/x"))))  # another backend

    def test_which_modules(self):
        """Never one too few: that would be an entry of the plan that nobody follows"""
        modules = {"a": {"functions": ["f", "shared"], "slp": False, "names": False}, "b": {"functions": ["g", "shared"], "slp": True, "names": False}, "c": {"functions": ["h"], "slp": False, "names": False}}
        of = lambda slp=False, **made: checkpoint.touched({"schema": "evis.plan.v1", "digests": {"a": 1}, **made}, modules, slp)  # noqa: E731
        self.assertEqual(of(stage2_lowering=[{"function": "f"}]), ["a"])
        self.assertEqual(of(stage2_lowering=[{"function": "shared"}]), ["a", "b"])  # an inline function with a copy in each module
        self.assertEqual(of(stage2_lowering=[{"function": "h"}], stage3_anti_slp=[{"function": "g"}]), ["b", "c"])
        self.assertEqual(of(stage1_hints=[{"module": "c", "function": "h"}]), ["c"])
        self.assertEqual(of(stage2_lowering=[{"function": "f"}], slp=True), ["a", "b"])  # EVIS_ANTI_SLP=auto looks at functions that no entry names
        modules["c"]["names"] = True
        self.assertEqual(of(stage2_lowering=[{"function": "f"}]), ["a", "c"])
        for made in ({"stage2_lowering": [{"function": "nowhere"}]}, {"stage1_hints": [{"module": "nowhere", "function": "f"}]}, {"stage0_clang_guards": [{"function": "f"}]}, {"stage9_new": [{"function": "f"}]}, {"pixel_kernels": [{"function": "f"}]}):
            with self.subTest(made=made):
                self.assertEqual(of(**made), ["a", "b", "c"])

    def test_the_sections_of_a_plan(self):
        """Everything with entries in it is known to `touched`, or makes it replay everything"""
        empty = plan_schema.empty_plan() if hasattr(plan_schema, "empty_plan") else {}
        for k, v in empty.items():
            if isinstance(v, list):
                self.assertTrue(k.startswith("stage") or k == "pixel_kernels", k)

    def test_folder_in_rlink(self):
        long = "/" + "a" * 200
        for old_, new in (("/o", "/other/one"), ("/o", long), (long, "/o"), ("/ö", "/o")):
            size = lambda s: bytes([len(s.encode())]) if len(s.encode()) < 128 else bytes([len(s.encode()) & 127 | 128, len(s.encode()) >> 7])  # noqa: E731
            data = lambda s: b"rustlink\0" + size(s) + s.encode() + b"\xc1" + b"rest /o"  # noqa: E731
            self.assertEqual(checkpoint.redirect(data(old_), old_, new), data(new))
        for bad in (b"nothing", b"\x02/o\xc1\x02/o\xc1"):
            with self.assertRaises(checkpoint.Lost):
                checkpoint.redirect(bad, "/o", "/p")

    def test_jobserver(self):
        """Tokens are taken only if there are some, and all of them come back"""
        r, w = os.pipe()
        try:
            for f in (r, w):
                os.set_inheritable(f, True)
            os.write(w, b"+-")
            d = WORK / "tokens"
            for how in (f"-j3 --jobserver-auth={r},{w}", f" -j --jobserver-fds={r},{w}"):
                with mock.patch.dict(os.environ, {"MAKEFLAGS": how}):
                    os.environ.pop("CARGO_MAKEFLAGS", None)
                    t = checkpoint.Tokens()
                    self.assertEqual([t.take() for _ in range(3)], [True, True, False])
                    t.give()
                    self.assertEqual([t.take(), t.take()], [True, False])
                    t.close()
                    self.assertFalse(fcntl.fcntl(r, fcntl.F_GETFL) & os.O_NONBLOCK)  # the file is shared with Cargo
                    log, jobs = d / "log", []
                    fresh(d)
                    for i in range(7):
                        (d / str(i)).mkdir()
                        jobs.append((str(i), d / str(i), ["sh", "-c", f"echo + >> {log}; sleep 0.05; echo - >> {log}"], dict(os.environ)))
                    checkpoint.run_all(jobs)
                    level = list(itertools.accumulate(1 if x == "+" else -1 for x in log.read_text().split()))
                    self.assertEqual((len(level), level[-1]), (14, 0))
                    self.assertLessEqual(max(level), 3)  # one is free, and two tokens
                    with self.assertRaisesRegex(checkpoint.Lost, "3 could not be compiled.*words"):
                        checkpoint.run_all([*jobs[:3], ("3", d / "3", ["sh", "-c", "echo words >&2; exit 1"], dict(os.environ)), *jobs[4:]])
                self.assertEqual(sorted(os.read(r, 9)), sorted(b"+-"))
                os.write(w, b"+-")
        finally:
            os.close(r), os.close(w)

    def test_options_for_the_front_end(self):
        """What the object from raw.ll is made with: all but the preprocessor and the language"""
        with tempfile.TemporaryDirectory(dir=WORK) as d:
            argv = ["-O3", "-Iinc", "-I", "inc2", "-DX=1", "-D", "Y", "-std=gnu11", "-Wall", "-w", "-mavx2", "-fPIC", "-MD", "-MF", "x.d", "-isystem", "sys", "-g", "-c", "x.c", "-ox.o"]
            o = cc.Once("clang", argv, Path("x.c"), Path(d) / "x.o")
            self.assertEqual(o.given, "x.c")
            self.assertEqual([a for g in o.groups if not o.FRONT.fullmatch(g[0]) for a in g], ["-O3", "-mavx2", "-fPIC", "-g"])
            self.assertEqual(o.object(), "x.o")

    def test_old_llvm_folder(self):
        """opt and llc come from the same place in both modes"""
        found = []
        for mode in MODES:
            with mock.patch.dict(os.environ, {"EVIS_SINGLE_FRONTEND": mode}):
                old.llvm.cache_clear()
                found.append(old.llvm().resolve())
        old.llvm.cache_clear()
        self.assertEqual(*found)


if __name__ == "__main__":
    unittest.main()

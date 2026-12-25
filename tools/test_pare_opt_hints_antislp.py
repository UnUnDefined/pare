#!/usr/bin/env python3
"""64-bit multiplications stay out of vectors where the processor cannot multiply those, and nowhere else. And hints under fat LTO.

    python3 -B tools/test_pare_opt_hints_antislp.py [-v] [class or test ...]

Real rustc, the real plugin. Each function of `SOURCE` stands for one kind of code. Work files go to target/pare-opt-hints/test-antislp/,
one directory for each class, so the classes may run side by side.
"""
import ctypes as ct
import functools
import json
import os
import random
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from pare_opt_hints import antislp, build, planner  # noqa: E402

WORK = ROOT / "target/pare-opt-hints/test-antislp"

# Four lanes that are stirred with 64-bit multiplications, in the ways of seahash and of xxh64 with its state in memory, with other constants.
LANES = {
    "lanes_diffuse": """let mut a = [k ^ 0x1234567, k ^ 0x89abcde, !k, k.rotate_left(9)]; for c in p.chunks_exact(4) { for i in 0..4 { let mut x = (a[i] ^ c[i]).wrapping_mul(0x9fb21c651e98df25);
        x ^= (x >> 32) >> (x >> 60); a[i] = x.wrapping_mul(0x9fb21c651e98df25); } a = [a[1], a[2], a[3], a[0]]; } a[0] ^ a[1] ^ a[2] ^ a[3]""",
    "lanes_rotate": """let mut s = black_box([k.wrapping_add(77), k.wrapping_add(5), k, k.wrapping_sub(3)]); let mut a = *black_box(&s); for c in p.chunks_exact(4) { for i in 0..4 {
        a[i] = a[i].wrapping_add(c[i].wrapping_mul(0xd6e8feb86659fd93)).rotate_left(31).wrapping_mul(0xa0761d6478bd642f); } }
        s = a; black_box(&s); s[0].rotate_left(1) ^ s[1].rotate_left(7) ^ s[2].rotate_left(12) ^ s[3].rotate_left(18)""",
}
OTHERS = {
    # SLP is right about these, and they have to stay as they are.
    "float_lanes": """let q = p.as_ptr() as *const f64; let mut a = [k as f64, 1.5, 2.5, 3.5]; for i in 0..p.len() / 4 { for j in 0..4 { let x = unsafe { *q.add(4 * i + j) }; a[j] = a[j] * 0.5 + x; } }
        a[0].to_bits() ^ a[1].to_bits() ^ a[2].to_bits() ^ a[3].to_bits()""",
    "word_lanes": """let mut a = [k as u32, 5, 6, 7]; for c in p.chunks_exact(4) { for i in 0..4 { a[i] = (a[i] ^ c[i] as u32).wrapping_add(0x9e3779b9); a[i] ^= a[i] >> 15; } }
        a.iter().fold(0u64, |t, &x| t.rotate_left(17) ^ x as u64)""",
    # Multiplications that a vector does in one instruction, since the factors have 32 bits.
    "half_lanes": """let mut a = [k, 5u64, 6, 7]; for c in p.chunks_exact(4) { for i in 0..4 { a[i] = (a[i] & 0xffff_ffff).wrapping_mul(c[i] & 0xffff_ffff) ^ (a[i] >> 32); } } a[0] ^ a[1] ^ a[2] ^ a[3]""",
    # Vectors can multiply 32 bits, slowly. Only the arm `words` looks at them.
    "short_lanes": """let mut s = black_box([k as u32, 5, 6, 7]); let mut a = *black_box(&s); for c in p.chunks_exact(4) { for i in 0..4 {
        a[i] = a[i].wrapping_add((c[i] as u32).wrapping_mul(0x85ebca77)).rotate_left(13).wrapping_mul(0x9e3779b1); } }
        s = a; black_box(&s); s[0].rotate_left(1) as u64 ^ s[1].rotate_left(7) as u64 ^ s[2].rotate_left(12) as u64 ^ s[3].rotate_left(18) as u64""",
    # A sum of products, as in the predictors of audio codecs. SLP packs it and that costs nothing.
    "dot": """let c = black_box([k as i64, 5, -7, 11]); let mut h = [1i64, 2, 3, 4]; let mut t = 0u64; for &x in p { let s = (c[0].wrapping_mul(h[0]).wrapping_add(c[1].wrapping_mul(h[1])).wrapping_add(c[2].wrapping_mul(h[2]))
        .wrapping_add(c[3].wrapping_mul(h[3]))) >> 9; h = [h[1], h[2], h[3], (s as i32 ^ x as i32) as i64]; t = t.wrapping_add(s as u64); } t""",
    # Every multiplication waits for the one before.
    "one_lane": """let mut a = k; for &x in p { a = (a ^ x).wrapping_mul(0x9fb21c651e98df25); a ^= a >> 29; a = a.wrapping_mul(0xa0761d6478bd642f); a ^= a >> 32; } a""",
    # The multiplications are wrong in vectors and the floating point next to them is right. Then LLVM has its way.
    "mixed": """let q = p.as_ptr() as *const f64; let mut a = [k ^ 0x1234567, k ^ 0x89abcde, !k, k.rotate_left(9)]; let mut f = [k as f64, 1.5, 2.5, 3.5]; for (n, c) in p.chunks_exact(4).enumerate() {
        for i in 0..4 { let mut x = (a[i] ^ c[i]).wrapping_mul(0x9fb21c651e98df25); x ^= (x >> 32) >> (x >> 60); a[i] = x.wrapping_mul(0x9fb21c651e98df25); } a = [a[1], a[2], a[3], a[0]];
        for j in 0..4 { f[j] = f[j] * 0.5 + unsafe { *q.add(4 * n + j) }; } }
        a[0] ^ a[1] ^ a[2] ^ a[3] ^ f[0].to_bits() ^ f[1].to_bits() ^ f[2].to_bits() ^ f[3].to_bits()""",
}
FUNCTIONS = {**LANES, **OTHERS}
SOURCE = '#![crate_type = "cdylib"]\n#![allow(unused)]\nuse std::hint::black_box;\n' + "".join(f"""
fn body_{n}(p: &[u64], k: u64) -> u64 {{ {b} }}
#[no_mangle] #[inline(never)] pub unsafe extern "C" fn {n}(p: *const u64, n: usize, k: u64) -> u64 {{ body_{n}(std::slice::from_raw_parts(p, n), k) }}
""" for n, b in FUNCTIONS.items())
WIDE = re.compile(r"\b(v?pmuludq|vpmullq)\b")


def compile_(where, arm, cpu="x86-64-v3", options=(), more=None, source=SOURCE, name="t"):
    """The library, and {function: what the plugin wrote about it}."""
    where.mkdir(parents=True, exist_ok=True)
    src, tag = where / f"{name}.rs", f"{name}-{arm}-{cpu}" + "".join(re.sub(r"\W", "", x) for x in options)
    if not src.exists() or src.read_text() != source:
        src.write_text(source)
    so = where / f"{tag}.so"
    build.rustc(src, so, arm, where / tag, None, ("-Cpanic=abort", f"-Ctarget-cpu={cpu}", *options), more)
    log = where / tag / "antislp.jsonl"
    return so, {r["function"]: r for r in map(json.loads, log.read_text().splitlines())} if log.exists() else {}


def code(so, name):
    text = subprocess.run(["objdump", "-d", "--no-show-raw-insn", f"--disassemble={name}", so], capture_output=True, text=True, check=True).stdout
    return "\n".join(x.split(":\t", 1)[1] for x in text.splitlines() if ":\t" in x)


def call(so, name, words, k):
    f = getattr(ct.CDLL(str(so)), name)
    f.argtypes, f.restype = (ct.c_void_p, ct.c_size_t, ct.c_uint64), ct.c_uint64
    return f((ct.c_uint64 * max(1, len(words)))(*words), len(words), k)


@functools.lru_cache(None)
def libraries(where):
    shutil.rmtree(WORK / where, ignore_errors=True)
    return {a: compile_(WORK / where, a) for a in ("native", "idle", "antislp", "words")}


class Lanes(unittest.TestCase):
    def setUp(self):
        self.libs = libraries("lanes")

    def test_llvm_packs_them_by_itself(self):
        for f in LANES:
            self.assertRegex(code(self.libs["native"][0], f), WIDE, f"{f}: then there is nothing to do here")

    def test_multiplied_one_by_one(self):
        so, said = self.libs["antislp"]
        for f in LANES:
            text = code(so, f)
            self.assertNotRegex(text, WIDE, f)
            self.assertGreaterEqual(len(re.findall(r"\bimul\b", text)) + len(re.findall(r"\bmulx\b", text)), 4, f)
            self.assertEqual(said[f]["what"], "without SLP")
            self.assertGreater(said[f]["multiplications"], 0)

    def test_everything_else_is_untouched(self):
        """Not one function of the library is another one, but for the lanes."""
        old, new, said = antislp.functions(self.libs["idle"][0]), antislp.functions(self.libs["antislp"][0]), self.libs["antislp"][1]
        self.assertGreater(len(old), 100)
        self.assertEqual({f for f in old.keys() | new.keys() if old.get(f) != new.get(f)}, set(LANES))
        self.assertEqual({f for f, r in said.items() if r["what"] == "without SLP"}, set(LANES))

    def test_a_sum_of_products_is_no_mixing(self):
        self.assertRegex(code(self.libs["native"][0], "dot"), WIDE, "then this shows nothing")
        self.assertNotIn("dot", self.libs["antislp"][1])

    def test_32_bits_only_if_asked(self):
        for arm, vectors in (("native", True), ("antislp", True), ("words", False)):
            (self.assertRegex if vectors else self.assertNotRegex)(code(self.libs[arm][0], "short_lanes"), r"\bvpmulld\b", arm)

    def test_llvm_still_makes_vectors(self):
        so = self.libs["antislp"][0]
        self.assertRegex(code(so, "float_lanes"), r"\bv(add|mul|fn?m\w+)pd\b")
        self.assertRegex(code(so, "word_lanes"), r"\bvp(addd|xor)\b")

    def test_floating_point_goes_first(self):
        self.assertEqual(self.libs["antislp"][1]["mixed"]["what"], "SLP packs floating point too")

    def test_same_results(self):
        rng = random.Random(3)
        for f in FUNCTIONS:
            for n in (0, 1, 3, 4, 5, 8, 31, 64, 257):
                words = [rng.choice((0, 1, 2**63, 2**64 - 1, rng.getrandbits(64), rng.getrandbits(32))) for _ in range(n)]
                k = rng.getrandbits(64)
                got = {a: call(so, f, words, k) for a, (so, _) in self.libs.items()}
                self.assertEqual(len(set(got.values())), 1, f"{f} {n}: {got}")

    def test_off(self):
        """`idle` loads the plugin and says no. That is the program of a compiler without plugins."""
        old, new = antislp.functions(self.libs["native"][0]), antislp.functions(self.libs["idle"][0])
        self.assertEqual([f for f in FUNCTIONS if old[f] != new[f]], [])


class Processors(unittest.TestCase):
    """What the processor can do is asked of LLVM, and the name alone is enough."""

    def check(self, cpu, expected, *options):
        so, said = compile_(WORK / "processors", "antislp", cpu, options)
        for f in LANES:
            self.assertEqual(f in said, expected, f"{cpu} {options} {f}: {said.get(f)}")  # nothing is tried where the instruction exists
            if expected:
                self.assertNotRegex(code(so, f), WIDE, f"{cpu} {options} {f}")

    def test_plain_x86_64(self):
        self.check("x86-64", True)

    def test_avx512dq_by_name(self):
        self.check("x86-64-v4", False)

    def test_avx512dq_by_feature(self):
        self.check("x86-64-v3", False, "-Ctarget-feature=+avx512f,+avx512dq,+avx512vl")

    def test_avx512_without_dq(self):
        self.check("x86-64-v3", True, "-Ctarget-feature=+avx512f")

    def test_taken_away(self):
        self.check("x86-64-v4", True, "-Ctarget-feature=-avx512dq")


class Defaults(unittest.TestCase):
    """An idle plugin leaves SLP alone. Explicitly requesting anti-SLP enables the trial."""

    def said(self, tag, **env):
        where = WORK / f"defaults-{tag}"
        shutil.rmtree(where, ignore_errors=True)
        where.mkdir(parents=True)
        src, so = where / "t.rs", where / "t.so"
        src.write_text(SOURCE)
        r = subprocess.run(["rustc", "--edition=2021", "-Copt-level=3", "-Ctarget-cpu=x86-64-v3", "-Ccodegen-units=1", f"-Zllvm-plugins={build.plugins()[0]}", src, "-o", so],
                           env={**build.clean(), **{k: str(v) for k, v in env.items()}}, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])
        return bool(WIDE.search(code(so, "lanes_diffuse")))

    def test_on(self):
        self.assertFalse(self.said("on", PARE_HINTS_ANTISLP=1))

    def test_off(self):
        self.assertTrue(self.said("idle"))
        self.assertTrue(self.said("off", PARE_HINTS_ANTISLP=0))

    def test_recording_changes_nothing(self):
        (WORK / "defaults-record-out").mkdir(parents=True, exist_ok=True)
        self.assertTrue(self.said("record", PARE_HINTS_RECORD=WORK / "defaults-record-out"))


# Two crates. The panics of `guarded` are dead for a reason LLVM does not see, and it calls another function of the same crate.
DEP = """#![crate_type = "rlib"]
use std::hint::black_box;
#[inline(never)] pub fn step(t: u32, x: u32) -> u32 { t.wrapping_mul(31) ^ (x >> 3) }
#[inline(never)] pub fn guarded(s: &[u32]) -> u64 { const T: [u32; 5] = [7, 11, 13, 17, 19]; let mut t = 1u32;
    for &x in s { t = step(t, x).wrapping_add(T[(x.wrapping_mul(x) & 7) as usize]); } t as u64 }
""" + "".join(f"#[inline(never)] pub fn {n}(p: &[u64], k: u64) -> u64 {{ {b} }}\n" for n, b in LANES.items())
MAIN = """use std::hint::black_box;
#[inline(never)] fn local(s: &[u32]) -> u64 { let mut t = 0u32; for &x in s { let r = x.wrapping_mul(x) & 7; if r == 5 { panic!("five") } t = dep::step(t, x ^ r); } t as u64 }
fn main() { let s: Vec<u32> = (0..999u32).map(|x| x.wrapping_mul(0x9e3779b9)).collect(); let p: Vec<u64> = s.iter().map(|&x| x as u64 * 0x100000001b3).collect();
    println!("{} {} {} {}", dep::guarded(black_box(&s)), local(black_box(&s)), dep::lanes_diffuse(black_box(&p), 5), dep::lanes_rotate(black_box(&p), 6)); }
"""


class FatLTO(unittest.TestCase):
    """The link optimizes everything once more, in a pipeline of its own."""
    WHERE = WORK / "fat"

    @classmethod
    def program(cls, arm, manifest=None, more=None):
        w, keep = cls.WHERE, cls.WHERE / arm
        fat = ("-Cpanic=abort", f"--remap-path-prefix={w}=/src")
        build.rustc(w / "dep.rs", w / f"libdep-{arm}.rlib", arm if arm != "record" else "idle", w / f"{arm}-dep", manifest, (*fat, "--crate-name=dep", "-Cembed-bitcode=yes"))
        exe = w / f"main-{arm}"
        build.rustc(w / "main.rs", exe, arm, keep, manifest, (*fat, "-Clto=fat", f"--extern=dep={w / f'libdep-{arm}.rlib'}"), more)
        return exe

    @classmethod
    def setUpClass(cls):
        w = cls.WHERE
        shutil.rmtree(w, ignore_errors=True)
        w.mkdir(parents=True)
        (w / "dep.rs").write_text(DEP)
        (w / "main.rs").write_text(MAIN)
        cls.exes = {a: cls.program(a) for a in ("native", "record", "antislp")}
        mine = {f for m, f in planner.read_records(w / "record/record") if re.search(r"guarded|local", f)}
        cls.manifest = planner.plan(w / "record/contracts", w / "record/record", workers=1, only=mine, everywhere=True)
        (w / "hints.json").write_text(planner.seal(cls.manifest))
        cls.exes["hints"] = cls.program("hints", w / "hints.json")
        cls.stats = [json.loads(x) for x in (w / "hints/stats.jsonl").read_text().splitlines()] if (w / "hints/stats.jsonl").exists() else []

    @staticmethod
    def functions(exe):
        """{symbol: machine code} of what the two crates define."""
        text = subprocess.run(["objdump", "-d", "--no-show-raw-insn", exe], capture_output=True, text=True, check=True).stdout
        return {m[1]: m[2] for m in re.finditer(r"^[0-9a-f]+ <(\S*(?:lanes_diffuse|lanes_rotate|guarded|local)\S*)>:\n(.*?)(?:\n\n|\Z)", text, re.M | re.S)}

    def named(self, arm, name):
        found = [c for f, c in self.functions(self.exes[arm]).items() if name in f]
        self.assertEqual(len(found), 1, f"{arm}: {name}")
        return found[0]

    def test_every_function_is_recorded_once(self):
        files = list((self.WHERE / "record/record").glob("*.jsonl"))
        names = [json.loads(x)["function"] for f in files for x in f.read_text().splitlines()]
        self.assertEqual(len(names), len(set(names)))
        for f in ("guarded", "local", "step"):
            self.assertEqual(sum(f in n for n in names), 1, f)

    def test_hints_are_applied(self):
        planned = self.manifest["summary"]["hints"]
        self.assertGreaterEqual(planned, 2, self.manifest["summary"])
        self.assertEqual({f["function"] for f in self.manifest["functions"]}, {f["function"] for f in self.manifest["functions"] if re.search("guarded|local", f["function"])})
        self.assertEqual(sum(s["applied"] for s in self.stats), planned, self.stats)

    def test_the_panics_are_gone(self):
        for f in ("guarded", "local"):
            self.assertRegex(self.named("native", f), r"panic", f)
            self.assertNotRegex(self.named("hints", f), r"panic", f)

    def test_multiplied_one_by_one(self):
        self.assertRegex(self.named("native", "lanes_diffuse"), WIDE)  # in this pipeline LLVM leaves the other one alone by itself
        for f in LANES:
            for arm in ("antislp", "hints"):
                self.assertNotRegex(self.named(arm, f), WIDE, f"{arm} {f}")

    def test_same_results(self):
        said = {a: subprocess.run([e], capture_output=True, text=True, check=True).stdout for a, e in self.exes.items()}
        self.assertEqual(len(set(said.values())), 1, said)

    def test_changed_source_is_refused(self):
        """The manifest is about another function that has the same name: one constant differs, in the function that `guarded` calls."""
        main, dep = self.WHERE / "main.rs", self.WHERE / "dep.rs"
        dep.write_text(DEP.replace("wrapping_mul(31)", "wrapping_mul(33)"))
        try:
            self.program("facts", self.WHERE / "hints.json")
        finally:
            dep.write_text(DEP)
        stats = [json.loads(x) for x in (self.WHERE / "facts/stats.jsonl").read_text().splitlines()]
        self.assertEqual(sum(s["applied"] for s in stats), 0, stats)
        self.assertEqual({k for s in stats for k in s["skipped"]}, {"the function is not the one of the proof"})
        self.assertTrue(main.exists())


if __name__ == "__main__":
    build.isolate()
    unittest.main()

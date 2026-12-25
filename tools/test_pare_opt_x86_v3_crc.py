#!/usr/bin/env python3
"""Layer 2B for processors that are only named, for CRCs by several tables, and for tables with padding beside them.

    python3 -B tools/test_pare_opt_x86_v3_crc.py [Class ...]

    Processors   -C target-cpu=x86-64-v3 and others: a function gets the kernels that its processor has, and no others
    Lsb32 Msb32  CRC-32 by one, 4, 8 and 16 tables, read byte by byte or in words, in registers of both widths
    Lsb64 Msb64  the same for CRC-64
    Unwritten    words that may never have been written: when a CRC over them is lowered, and that the kernel freezes them
    Padding      tables in a struct with padding or an address: read right, and refused if a lookup could touch the padding
    Val2         the loops of crcxx that the two CRC workloads of Val-2 run
    Aligned      `bench_x86.py --align64`

The classes share nothing but the proofs on disk, so they may run side by side. What a loop has to compute is judged by a CRC written
here bit by bit, by published check values, and by rustc's own code. What a processor has is judged by `rustc --print cfg`.
"""
import copy
import ctypes
import json
import os
import random
import re
import shutil
import sys
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path[:0] = [str(TOOLS), str(TOOLS / "pare_bench")]

import iced_x86 as iced  # noqa: E402
import test_pare_opt_x86 as base  # noqa: E402
from pare_contract import region as regions, schema  # noqa: E402
from pare_opt_x86 import bench_x86, kernels, planner, proofs  # noqa: E402

WORK = ROOT / "target/pare-opt-x86-v3-crc"
CHECK = b"123456789"


def setUpModule():
    base.quiet()
    proofs.ensure()


def folder(name):
    d = WORK / name
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    return d


def rustc(source, out, *flags, plugins=True, env=None):
    base.run(["rustc", "--edition=2021", "-Cpanic=abort", "-Ccodegen-units=1", "-Copt-level=3", "--cap-lints=allow", "--crate-type=cdylib", "--crate-name=loops",
              *(bench_x86.plugins().split() if plugins else []), source, "-o", out, *flags], env)
    return out


def planned(source, d, *flags):
    """What the planner makes of a library: entries, evidence, refusals."""
    for x in ("contracts", "survey"):
        (d / x).mkdir(parents=True)
    rustc(source, d / "survey.so", *flags, env={"PARE_CONTRACT_OUT": d / "contracts", "PARE_X86_SURVEY": d / "survey", **{f"PARE_CONTRACT_{k}": v for k, v in bench_x86.rb.MODES.items()}})
    return planner.make(d / "contracts", d / "survey", 1)


def lowered(source, d, entries, *flags):
    """(library, function -> [(action, why)])"""
    d.mkdir(parents=True, exist_ok=True)
    kernels.write_plan(d / "plan.json", entries)
    (d / "log").unlink(missing_ok=True)
    so, said = rustc(source, d / "lowered.so", *flags, env={"PARE_X86_PLAN": d / "plan.json", "PARE_X86_LOG": d / "log"}), {}
    for x in map(json.loads, (d / "log").read_text().splitlines() if (d / "log").exists() else []):
        said.setdefault(x["function"], []).append((x["action"], x["why"]))
    return so, said


def moved(source, d, entries, *flags):
    """The entries for the same loops compiled with other flags. The attributes are part of a fingerprint, so each gets its new one. What
    a turn computes is compared by the plugin again."""
    (d / "prints").mkdir(parents=True)
    rustc(source, d / "prints.so", *flags, env={"PARE_X86_SURVEY": d / "prints"})
    prints, _ = planner.surveys(d / "prints")
    return [{**{k: v for k, v in e.items() if k != "digest"}, "ir": next(iter(prints[e["hook"], e["function"]]))} for e in entries]


def code(so, name):
    return " ".join(map(str, base.listing(base.symbol(so, name))))


# -- processors ------------------------------------------------------------------------------------------------------------

SMALL_RS = """
type P = *const u8;
#[no_mangle] pub unsafe extern "C" fn find_eq1(p: P, n: usize) -> usize { let mut i = 0; while i < n { if *p.add(i) == b'"' { break } i += 1; } i }
const HEX: [u8; 256] = { let mut t = [255u8; 256]; let mut i = 0; while i < 10 { t[48 + i] = i as u8; i += 1; } i = 0; while i < 6 { t[65 + i] = 10 + i as u8; t[97 + i] = 10 + i as u8; i += 1; } t };
#[no_mangle] pub unsafe extern "C" fn hex_decode(p: P, n: usize, out: *mut u8) -> usize {
    let mut i = 0; while i < n { let h = HEX[*p.add(2 * i) as usize]; if h == 255 { break } let l = HEX[*p.add(2 * i + 1) as usize]; if l == 255 { break } *out.add(i) = h << 4 | l; i += 1; } i }
#[no_mangle] pub unsafe extern "C" fn mul_acc(y: *mut u64, x: *const u64, n: usize, m: u64) -> u64 {
    let mut c = 0u64; for i in 0..n { let t = *y.add(i) as u128 + *x.add(i) as u128 * m as u128 + c as u128; *y.add(i) = t as u64; c = (t >> 64) as u64; } c }
#[no_mangle] pub unsafe extern "C" fn crc32c(p: P, n: usize, mut c: u32) -> u32 {
    for i in 0..n { c ^= *p.add(i) as u32; let mut k = 0; while k < 8 { c = if c & 1 != 0 { (c >> 1) ^ 0x82f63b78 } else { c >> 1 }; k += 1; } } c }
static TAB: [u32; 256] = { let mut t = [0u32; 256]; let mut i = 0; while i < 256 { let mut c = i as u32; let mut k = 0; while k < 8 { c = if c & 1 != 0 { (c >> 1) ^ 0xedb88320 } else { c >> 1 }; k += 1; } t[i] = c; i += 1; } t };
#[no_mangle] pub unsafe extern "C" fn crc32(p: P, n: usize, c: u64) -> u64 { let mut c = c as u32; for i in 0..n { c = (c >> 8) ^ TAB[(c as u8 ^ *p.add(i)) as usize]; } c as u64 }
"""
KINDS = {"find_eq1": "scan", "hex_decode": "hex_decode", "mul_acc": "limbs", "crc32c": "crc32c", "crc32": "crc_fold"}
# rustc's names of what each kernel needs. For rustc the instruction `crc32` comes with sse4.2.
NEED = {"find_eq1": {"avx2", "bmi1", "bmi2"}, "hex_decode": {"avx2"}, "mul_acc": {"adx", "bmi2"}, "crc32c": {"sse4.2"}, "crc32": {"pclmulqdq", "ssse3"}}
WIDE = {"avx2", "vpclmulqdq"}
# name -> (target-cpu, target-feature, the functions with a kernel, bits of the registers that fold the CRC)
AVX2, ALL = "find_eq1 hex_decode crc32c", "find_eq1 hex_decode mul_acc crc32c crc32"
CASES = {
    "x86-64": ("x86-64", "", "", 0),
    "v2": ("x86-64-v2", "", "crc32c", 0),
    "v3": ("x86-64-v3", "", AVX2, 0),
    "v4": ("x86-64-v4", "", AVX2, 0),
    "haswell": ("haswell", "", AVX2 + " crc32", 128),
    "skylake": ("skylake", "", ALL, 128),
    "znver3": ("znver3", "", ALL, 256),
    "alderlake": ("alderlake", "", ALL, 256),
    "raptorlake": ("raptorlake", "", ALL, 256),
    "v3 without avx2": ("x86-64-v3", "-avx2", "crc32c", 0),
    "v3 without avx": ("x86-64-v3", "-avx", "crc32c", 0),
    "v3 without bmi2": ("x86-64-v3", "-bmi2", "hex_decode crc32c", 0),
    "v3 with pclmulqdq": ("x86-64-v3", "+pclmulqdq", AVX2 + " crc32", 128),
    "v3 with vpclmulqdq": ("x86-64-v3", "+vpclmulqdq", AVX2 + " crc32", 256),
    "v2 with avx2": ("x86-64-v2", "+avx2,+bmi1,+bmi2", AVX2, 0),
    "raptorlake without avx": ("raptorlake", "-avx", "mul_acc crc32c crc32", 128),
    "raptorlake without pclmulqdq": ("raptorlake", "-pclmulqdq", "find_eq1 hex_decode mul_acc crc32c", 0),
    "native": ("native", "", ALL, 256),
    "native without avx2": ("native", "-avx2", "mul_acc crc32c crc32", 128),
}


def flags_of(cpu, feature):
    return [f"-Ctarget-cpu={cpu}", *([f"-Ctarget-feature={feature}"] if feature else [])]


def allowed(*flags):
    """What rustc says that this processor has."""
    return set(re.findall(r'target_feature="([^"]+)"', base.run(["rustc", "--print", "cfg", *flags]).stdout))


def used(so, functions):
    """The extensions that the instructions of these functions belong to, by the names of rustc, as iced-x86 knows them."""
    names = {getattr(iced.CpuidFeature, x): x.lower().replace("sse4_", "sse4.") for x in dir(iced.CpuidFeature) if x.isupper()}
    return {names[f] for name in functions for i in iced.Decoder(64, base.symbol(so, name)) for f in i.cpuid_features()} & EXTENSIONS


# What compiled code may need and one of these processors lacks. Of the others rustc knows, like `xsaves` or `kl`, no loop here has any use.
EXTENSIONS = {"sse3", "ssse3", "sse4.1", "sse4.2", "popcnt", "avx", "avx2", "bmi1", "bmi2", "lzcnt", "movbe", "fma", "f16c", "adx", "pclmulqdq", "vpclmulqdq", "aes", "vaes", "gfni", "sha",
              "avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512cd", "avx512vbmi", "avx512vbmi2", "avx512ifma", "avx512vnni", "avx512bitalg", "avx512vpopcntdq", "sse4a", "tbm", "xop", "fma4"}


def compare_small(plain, so):
    """Some calls of each function, next to pages without access. Returns their number."""
    rng, both = random.Random(4), base.Pair(plain, so)
    lo, hi, out = both.src.lo, both.src.hi, both.dst.lo
    for n in [*range(0, 100, 3), 128, 200, 256, 1000, 4000]:
        for at in (hi - n, lo + n % 32):
            text = bytes(rng.choice(b"abcdefgh") for _ in range(n))
            both.call("find_eq1", (at, n), src=(at, text))
            if n:
                k = rng.randrange(n)
                both.call("find_eq1", (at, n), src=(at, text[:k] + b'"' + text[k + 1:]))
            data = rng.randbytes(n)
            both.call("crc32", (at, n, rng.getrandbits(32)), src=(at, data))
            both.call("crc32c", (at, n, rng.getrandbits(32)), src=(at, data), result=ctypes.c_uint32)
            digits = bytes(rng.choice(b"0123456789abcdefABCDEF") for _ in range(2 * n))
            for text in (digits, digits[:n] + b"x" + digits[n + 1:] if n else b""):
                both.call("hex_decode", (hi - 2 * n, n, out), src=(hi - 2 * n, text), out=(out, n))
        if n <= 500:
            ctypes.memmove(both.src.lo, rng.randbytes(8 * n), 8 * n)
            both.call("mul_acc", (out, both.src.lo, n, rng.getrandbits(64)), src=(out, rng.randbytes(8 * n)))
    return both.count


class Processors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = d = folder("processors")
        cls.source = d / "loops.rs"
        cls.source.write_text(SMALL_RS)
        cls.plain = rustc(cls.source, d / "plain.so", "-Ctarget-cpu=x86-64", plugins=False)
        cls.host = allowed("-Ctarget-cpu=native")
        cls.v3 = "-Ctarget-cpu=x86-64-v3"
        cls.entries, cls.evidence, cls.refused = planned(cls.source, d / "v3", cls.v3)

    def test_x86_64_v3_from_the_survey_to_the_program(self):
        """Nothing but -C target-cpu=x86-64-v3, as somebody would write it. The attribute is really only the name."""
        ir = base.run(["rustc", "--edition=2021", "--crate-type=lib", "--crate-name=loops", "-Copt-level=1", "--emit=llvm-ir", "-o", "-", self.v3, self.source]).stdout
        self.assertIn('"target-cpu"="x86-64-v3"', ir)
        self.assertNotIn("target-features", ir)
        self.assertEqual({e["function"]: e["kind"] for e in self.entries}, KINDS, self.refused)
        so, said = lowered(self.source, self.d / "v3", self.entries, self.v3)
        self.assertEqual({f for f, s in said.items() if s[0][0] == "lowered"}, set(AVX2.split()), said)
        self.assertIn(proofs.scan_code("eq1")[0], base.symbol(so, "find_eq1"))
        self.assertGreater(compare_small(self.plain, so), 300)

    def test_every_processor_gets_what_it_has(self):
        ran = 0
        for name, (cpu, feature, want, bits) in CASES.items():
            with self.subTest(name):
                flags = flags_of(cpu, feature)
                d, cfg = self.d / name.replace(" ", "_"), allowed(*flags)
                want = set(want.split())
                self.assertEqual(want, {f for f, need in NEED.items() if need <= cfg}, "rustc and this table disagree")
                self.assertEqual(bits, 0 if "crc32" not in want else 256 if WIDE <= cfg else 128, "rustc and this table disagree")
                so, said = lowered(self.source, d, moved(self.source, d, self.entries, *flags), *flags)
                self.assertEqual({f: s[0][0] for f, s in said.items()}, {f: "lowered" if f in want else "skipped" for f in KINDS}, said)
                self.assertTrue(all("not compiled for" in s[0][1] for f, s in said.items() if f not in want), said)
                text = {f: code(so, f) for f in KINDS}
                self.assertEqual({f for f in KINDS if proofs.scan_code("eq1")[0] in base.symbol(so, f)}, {"find_eq1"} & want)
                self.assertEqual([bool(re.search(rf"pclmul\w+ {r}mm", text["crc32"])) for r in "xy"], [bits > 0, bits == 256])
                self.assertEqual(bool(re.search(r"\bcrc32 ", text["crc32c"])), "crc32c" in want)
                limbs = [kernels.mul_acc_symbol()] if re.search(rf" {kernels.mul_acc_symbol()}$", base.run(["nm", so]).stdout, re.M) else []
                self.assertEqual(bool(limbs), "mul_acc" in want)
                self.assertEqual(used(so, [*KINDS, *limbs]) - cfg, set(), "an instruction that this processor does not have")
                if cfg & EXTENSIONS <= self.host:
                    self.assertGreater(compare_small(self.plain, so), 300)
                    ran += 1
        self.assertGreaterEqual(ran, len(CASES) - 2)  # the i9-14900K has no AVX-512, and no SSE4a, which is AMD's

    def test_a_module_for_something_else_gets_nothing(self):
        """The same functions, called code for a machine with pointers of 32 bits: no kernel, no crash."""
        ir = self.d / "in.ll"
        base.run(["rustc", "--edition=2021", "-Cpanic=abort", "-Ccodegen-units=1", "-Copt-level=3", "-Cno-prepopulate-passes", "--emit=llvm-ir", "--crate-type=lib", "--crate-name=loops", self.v3, self.source, "-o", ir])
        text, tried = ir.read_text(), {}
        cases = {"as it is": text, "x32": text.replace("x86_64-unknown-linux-gnu", "x86_64-unknown-linux-gnux32")}
        for name, t in cases.items():
            d = self.d / f"opt_{name.replace(' ', '_')}"
            (d / "survey").mkdir(parents=True)
            (d / "in.ll").write_text(t)
            opt = lambda env: base.run([proofs.LLVM / "opt", f"-load-pass-plugin={kernels.plugin()}", "-passes=default<O3>", d / "in.ll", "-o", d / "out.bc"], {**base.LIB, **env})  # noqa: E731
            opt({"PARE_X86_SURVEY": d / "survey"})
            prints, _ = planner.surveys(d / "survey")
            kernels.write_plan(d / "plan.json", [{**{k: v for k, v in e.items() if k != "digest"}, "ir": next(iter(prints[e["hook"], e["function"]]))} for e in self.entries])
            opt({"PARE_X86_PLAN": d / "plan.json", "PARE_X86_LOG": d / "log"})
            tried[name] = {x["function"] for x in map(json.loads, (d / "log").read_text().splitlines()) if x["action"] == "lowered"}
        self.assertEqual(tried, {"as it is": set(AVX2.split()), "x32": set()})


# -- CRCs by several tables --------------------------------------------------------------------------------------------------

def mirrored(x, w):
    return int(f"{x:0{w}b}"[::-1], 2)


def crc_of(data, state, poly, w, lsb):
    """The definition, one bit after the other."""
    full = (1 << w) - 1
    for byte in data:
        for i in range(8):
            if lsb:
                out = (state ^ byte >> i) & 1
                state = state >> 1 ^ (poly if out else 0)
            else:
                out = (state >> w - 1 ^ byte >> 7 - i) & 1
                state = (state << 1 & full) ^ (poly if out else 0)
    return state


# name -> (width, lowest bit first?, polynomial as the loop has it, published check value with ones at the start, and at the end if so)
IEEE, CRC32C, BZIP2 = (32, True, 0xEDB88320, 0xCBF43926), (32, True, 0x82F63B78, 0xE3069283), (32, False, 0x04C11DB7, 0xFC891918)
XZ, WE = (64, True, 0xC96C5795D7870F42, 0x995DC9BBDF1939FA), (64, False, 0x42F0E1EBA9EA3693, 0x62EC59E3F1A4F00A)
ISO, NVME = (64, True, mirrored(0x1B, 64), 0xB90956C775A41001), (64, True, mirrored(0xAD93D23594C93659, 64), 0xAE8B14860A799888)


def step(w, lsb, n, word, table):
    """One turn: n bytes at p by n tables. `word` = 0 reads bytes, else words of so many bytes, highest byte first for the other order."""
    size, lines = w // 8, []
    if word:
        for k in range(n // word):
            read = f"(p.add({k * word}) as *const u{8 * word}).read_unaligned()" + ("" if lsb else ".swap_bytes()")
            if k == 0:
                old = "c" if 8 * word == w else f"c as u{8 * word}" if lsb and 8 * word > w else f"(c as u{8 * word}) << {8 * word - w}" if 8 * word > w else f"c as u{8 * word}" if lsb else f"(c >> {w - 8 * word}) as u{8 * word}"
                read = f"{read} ^ ({old})"
            lines.append(f"let x{k} = {read};")
        byte = lambda j: f"(x{j // word} >> {8 * (j % word) if lsb else 8 * (word - 1 - j % word)}) as u8 as usize"  # noqa: E731
    else:
        byte = lambda j: (f"(*p.add({j}) ^ (c >> {8 * j if lsb else w - 8 - 8 * j}) as u8) as usize" if j < size else f"*p.add({j}) as usize")  # noqa: E731
    terms = [f"{table}[{n - 1 - j}][{byte(j)}]" for j in range(n)]
    if n < size:
        terms.append(f"(c {'>>' if lsb else '<<'} {8 * n})")
    return " ".join(lines) + " c = " + " ^ ".join(terms) + ";"


def tables(name, w, lsb, poly, n):
    turn = f"if c & 1 != 0 {{ (c >> 1) ^ {poly:#x} }} else {{ c >> 1 }}" if lsb else f"if c >> {w - 1} != 0 {{ (c << 1) ^ {poly:#x} }} else {{ c << 1 }}"
    more = "(o >> 8) ^ t[0][(o & 255) as usize]" if lsb else f"(o << 8) ^ t[0][(o >> {w - 8}) as usize]"
    first = f"i as u{w}" if lsb else f"(i as u{w}) << {w - 8}"
    return f"""const {name}: [[u{w}; 256]; {n}] = {{ let mut t = [[0u{w}; 256]; {n}]; let mut i = 0;
    while i < 256 {{ let mut c = {first}; let mut k = 0; while k < 8 {{ c = {turn}; k += 1; }} t[0][i] = c; i += 1; }}
    let mut j = 1; while j < {n} {{ i = 0; while i < 256 {{ let o = t[j - 1][i]; t[j][i] = {more}; i += 1; }} j += 1; }} t }};
"""


def function(name, w, turn, n):
    return f"#[no_mangle] pub unsafe extern \"C\" fn {name}(q: *const u8, n: usize, c: u64) -> u64 {{ let mut c = c as u{w}; let mut i = 0; while i < n {{ let p = q.add({n} * i); {turn} i += 1; }} c as u64 }}\n"


def forms(w):
    """name -> (CRC, tables, bytes per word or 0)"""
    out = {}
    for spec in (IEEE, BZIP2) if w == 32 else (XZ, WE):
        order = "lsb" if spec[1] else "msb"
        out[f"{order}{w}_by_1"] = spec, 1, 0
        for n in (4, 8, 16):
            out[f"{order}{w}_by_{n}_bytes"] = spec, n, 0
            for word in (4, 8):
                if word <= n and not (word > w // 8 and n % word) and not (word < w // 8 and n > word):
                    out[f"{order}{w}_by_{n}_u{8 * word}"] = spec, n, word
    out.update({"crc32c_by_16_bytes": (CRC32C, 16, 0), "crc32c_by_8_u64": (CRC32C, 8, 8)} if w == 32 else
               {"iso_by_1": (ISO, 1, 0), "iso_by_8_bytes": (ISO, 8, 0), "nvme_by_8_u64": (NVME, 8, 8), "nvme_by_16_bytes": (NVME, 16, 0)})
    return out


def library(these):
    text, have = "", set()
    for name, ((w, lsb, poly, _), n, word) in these.items():
        table = f"T{n}_{poly:X}"
        if table not in have:
            have.add(table)
            text += tables(table.replace("T", "C", 1), w, lsb, poly, n) + f"static {table}: [[u{w}; 256]; {n}] = {table.replace('T', 'C', 1)};\n"
        text += function(name, w, step(w, lsb, n, word, table), n)
    return text


class Sliced:
    """The checks for one width and one bit order. The four classes below run them."""
    width, lsb = 0, True

    @classmethod
    def setUpClass(cls):
        cls.d = d = folder(cls.__name__.lower())
        cls.forms, cls.source = {name: x for name, x in forms(cls.width).items() if x[0][1] == cls.lsb}, d / "loops.rs"
        cls.source.write_text(library(cls.forms))
        cls.plain = rustc(cls.source, d / "plain.so", "-Ctarget-cpu=native", plugins=False)
        cls.entries, cls.evidence, cls.refused = planned(cls.source, d / "wide", "-Ctarget-cpu=native")

    def test_the_library_itself_is_right(self):
        """Else the comparisons below would say nothing: published check values, and the definition for whole turns."""
        lib, rng = ctypes.CDLL(str(self.plain)), random.Random(7)
        for name, ((w, lsb, poly, check), n, _) in self.forms.items():
            f, ones = getattr(lib, name), (1 << w) - 1
            f.restype, f.argtypes = ctypes.c_uint64, [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint64]
            self.assertEqual(crc_of(CHECK, ones, poly, w, lsb) ^ ones, check, name)
            if n == 1:
                self.assertEqual(f(CHECK, 9, ones) ^ ones, check, name)
            for turns in (1, 2, 5):
                data, start = rng.randbytes(n * turns), rng.getrandbits(w)
                self.assertEqual(f(data, turns, start), crc_of(data, start, poly, w, lsb), name)

    def test_every_form_is_planned_as_what_it_is(self):
        """The planner reads width, order and polynomial off the loop, both solvers prove the turn and the kernel for this polynomial."""
        got = {e["function"]: (e["kind"], e.get("width"), e.get("order"), e.get("poly"), e["min"]) for e in self.entries}
        want = {name: ("crc_fold", w, "lsb" if lsb else "msb", f"{poly:x}", 64 // n) for name, ((w, lsb, poly, _), n, _) in self.forms.items()}
        self.assertEqual(got, want, self.refused)
        for e in self.entries:
            kernel = self.evidence[e["proof"]]["kernel"]
            self.assertEqual(kernel["fold"], f"{e['width']}:{e['order']}:{e['poly']}")
            self.assertGreaterEqual(kernel["queries"], 30)

    def test_the_same_results_in_registers_of_both_widths(self):
        narrow = ("-Ctarget-cpu=native", "-Ctarget-feature=-vpclmulqdq")
        made = {256: lowered(self.source, self.d / "wide", self.entries, "-Ctarget-cpu=native"),
                128: lowered(self.source, self.d / "narrow", moved(self.source, self.d / "narrow", self.entries, *narrow), *narrow)}
        for bits, (so, said) in made.items():
            self.assertEqual({f: s[0][0] for f, s in said.items()}, dict.fromkeys(self.forms, "lowered"), said)
            lib, rng = ctypes.CDLL(str(so)), random.Random(bits)
            for name, ((w, lsb, poly, _), n, _) in self.forms.items():
                text = code(so, name)
                self.assertEqual([bool(re.search(rf"pclmul\w+ {r}mm", text)) for r in "xy"], [True, bits == 256], name)
                f = getattr(lib, name)
                f.restype, f.argtypes = ctypes.c_uint64, [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint64]
                for size in (192, 336):  # against the definition, far enough for the kernel to run
                    data, start = rng.randbytes(size), rng.getrandbits(w)
                    self.assertEqual(f(data, size // n, start), crc_of(data, start, poly, w, lsb), name)
                self.assertGreater(base.exact_crc((self.plain, so, name, n)), 300, name)


class Lsb32(Sliced, unittest.TestCase):
    width, lsb = 32, True


class Msb32(Sliced, unittest.TestCase):
    width, lsb = 32, False


class Lsb64(Sliced, unittest.TestCase):
    width, lsb = 64, True


class Msb64(Sliced, unittest.TestCase):
    width, lsb = 64, False


class Unwritten(unittest.TestCase):
    """`read_unaligned` makes no promise that the memory was written. A loop that looks at such a word four times may see four numbers in
    LLVM. The gate says so, and only a kernel that freezes what it reads may take the loop."""

    def test_the_condition_is_met_by_a_freeze_and_by_nothing_else(self):
        d = folder("unwritten")
        these = {name: x for name, x in forms(32).items() if name in ("lsb32_by_4_bytes", "lsb32_by_8_u32", "msb32_by_8_u32")}
        source = d / "loops.rs"
        source.write_text(library(these))
        entries, evidence, refused = planned(source, d, "-Ctarget-cpu=native")
        self.assertEqual({e["function"] for e in entries}, set(these), refused)
        frozen = {e["function"]: evidence[e["proof"]]["frozen"] for e in entries}
        self.assertEqual(frozen["lsb32_by_4_bytes"], [])
        self.assertTrue(frozen["lsb32_by_8_u32"])
        for text in frozen["lsb32_by_8_u32"]:
            self.assertRegex(text, r"^load \d+ .*is initialized: it is used \d+ times and may be undef$")

        contracts = {c["metadata"]["function"]: c for c in schema.load(d / "contracts", check=False).contracts if c["kind"] == "loop"}
        region = planner.settled(regions.RegionContract(contracts["lsb32_by_8_u32"]))
        claim = planner.crc_claim(region)
        with self.assertRaisesRegex(planner.No, "initialized"):  # a kernel that does not freeze
            planner.crc_proof(region, claim)
        self.assertTrue(planner.crc_proof(region, claim, frozen=True).proved)
        real = planner.noundef_gate.judge
        for other in (("disjoint", "a | b is a sum"), ("initialized", "carried value 0 is initialized")):  # any other condition still stands
            node = next(i for i, n in enumerate(region.contract["body"]["nodes"]) if n["op"] != "load")
            need = planner.noundef_gate.Need(other[0], (node,), other[1])
            with mock.patch.object(planner.noundef_gate, "judge", lambda c, x=None: (r := real(c, x))._replace(requires=(*r.requires, need))):
                with self.assertRaisesRegex(planner.No, re.escape(other[1])):
                    planner.crc_proof(region, claim, frozen=True)

        kernels.write_plan(d / "plan.json", entries)
        # rustc keeps the names of values when it writes text, and with names it is another function. Hence the flag.
        ir = rustc(source, d / "lowered.ll", "-Ctarget-cpu=native", "-Zfewer-names=yes", "--emit=llvm-ir", env={"PARE_X86_PLAN": d / "plan.json"}).read_text()
        for name in these:
            body = re.search(rf"^define [^\n]*@{name}\(.*?^}}", ir, re.M | re.S)[0]
            words = re.findall(r"(%\S+) = load <32 x i8>", body)  # those of the kernel, LLVM has shorter ones for the turns that are left
            self.assertGreaterEqual(len(words), 4, name)
            for x in words:
                self.assertEqual(re.findall(rf"= (\w+) [^\n]*{re.escape(x)}(?![\w.])", body), ["freeze"], (name, x))


# -- tables with something beside them ---------------------------------------------------------------------------------------

def padded_source():
    w, lsb, poly, _ = IEEE
    text = tables("C1", w, lsb, poly, 1) + tables("C8", w, lsb, poly, 8) + tables("M1", 64, False, WE[2], 1)
    text += """
#[repr(C)] struct Behind { t: [[u32; 256]; 8], width: u8, refin: bool }
#[repr(C)] struct Front { width: u8, refin: bool, t: [[u64; 256]; 1] }
#[repr(C)] struct Named { name: &'static str, t: [[u32; 256]; 1], width: u8 }
#[repr(C)] struct Short { t: [u32; 255], last: u8 }
static BEHIND: Behind = Behind { t: C8, width: 32, refin: true };
static FRONT: Front = Front { width: 64, refin: false, t: M1 };
static NAMED: Named = Named { name: "CRC-32", t: C1, width: 32 };
static SHORT: Short = Short { t: { let mut t = [0; 255]; let mut i = 0; while i < 255 { t[i] = C1[0][i]; i += 1; } t }, last: C1[0][255] as u8 };
#[no_mangle] pub extern "C" fn parameters() -> usize { BEHIND.width as usize + BEHIND.refin as usize + FRONT.width as usize + FRONT.refin as usize + NAMED.name.len() + NAMED.width as usize + SHORT.last as usize }
"""
    text += function("behind", 32, step(32, True, 8, 0, "BEHIND.t"), 8) + function("front", 64, step(64, False, 1, 0, "FRONT.t"), 1) + function("named", 32, step(32, True, 1, 0, "NAMED.t"), 1)
    # Byte 255 finds three bytes of padding in its entry. No program may do that, and nothing may be proved with it.
    text += function("short", 32, "c = (c >> 8) ^ *(&SHORT as *const Short as *const u32).add((c as u8 ^ *p) as usize);", 1)
    return text


class Padding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = d = folder("padding")
        cls.source = d / "loops.rs"
        cls.source.write_text(padded_source())
        cls.plain = rustc(cls.source, d / "plain.so", "-Ctarget-cpu=native", plugins=False)
        cls.entries, cls.evidence, cls.refused = planned(cls.source, d, "-Ctarget-cpu=native")
        cls.contracts, cls.holes = {c["metadata"]["function"]: c for c in schema.load(d / "contracts", check=False).contracts if c["kind"] == "loop"}, planner.holes(d / "survey")

    def known(self, name):
        mine = {g["name"] for g in self.contracts[name]["globals"]}
        return copy.deepcopy({k: x for k, x in self.holes["optimizer_early", name].items() if k in mine})

    def test_the_contract_has_no_bytes_and_the_survey_has(self):
        """What this is all about. If contracts learn to write such a constant down one day, this test may go."""
        for name in ("behind", "front", "named", "short"):
            (g,) = self.contracts[name]["globals"]
            self.assertIsNone(g["bytes"])
            self.assertEqual(len(self.known(name)[g["name"]]["bytes"]), 2 * g["size"])
        sizes = {name: sum(hi - lo for lo, hi in self.known(name)[self.contracts[name]["globals"][0]["name"]]["without"]) for name in ("behind", "front", "named", "short")}
        self.assertEqual(sizes, {"behind": 2, "front": 6, "named": 8 + 7, "short": 3})  # the pointer in `named` has no value here either

    def test_they_are_lowered_and_right(self):
        got = {e["function"]: (e["width"], e["order"], e["poly"], e["min"]) for e in self.entries}
        self.assertEqual(got, {"behind": (32, "lsb", "edb88320", 8), "front": (64, "msb", "42f0e1eba9ea3693", 64), "named": (32, "lsb", "edb88320", 64)}, self.refused)
        for e in self.entries:
            self.assertEqual(len(self.evidence[e["proof"]]["lookups"]["tables"]), 1)
        so, said = lowered(self.source, self.d, self.entries, "-Ctarget-cpu=native")
        self.assertEqual({f: s[0][0] for f, s in said.items()}, dict.fromkeys(got, "lowered"), said)
        for name, e in got.items():
            self.assertRegex(code(so, name), r"pclmul\w+ ymm")
            self.assertGreater(base.exact_crc((self.plain, so, name, 64 // e[3])), 300)

    def test_a_lookup_that_may_read_padding_is_refused(self):
        self.assertIn("crc_fold: a lookup may read padding", self.refused)
        for name in ("behind", "front", "named"):  # and so are the good ones, if one byte of the table had no value
            c, known = self.contracts[name], self.known(name)
            r, facts = planner.filled(regions.RegionContract(c), known)
            self.assertEqual(len(facts["tables"]), 1)
            self.assertIsNotNone(r.contract["globals"][0]["bytes"])
            (x,) = known.values()
            offset = {"behind": 0, "front": 8, "named": 16}[name]
            for at in (offset, offset + 777, offset + 1023):
                spoiled = {k: {**v, "without": sorted([*x["without"], [at, at + 1]])} for k, v in known.items()}
                with self.assertRaisesRegex(planner.No, "padding"):
                    planner.filled(regions.RegionContract(c), spoiled)

    def test_other_bytes_are_other_loops(self):
        """One wrong bit in the table: no CRC, whether the planner sees it or the gate. A size that does not fit is not used at all."""
        c, known = self.contracts["behind"], self.known("behind")
        (key, x), = known.items()
        data = bytearray.fromhex(x["bytes"])
        data[1024 * 3 + 77] ^= 4
        r, _ = planner.filled(regions.RegionContract(c), {key: {**x, "bytes": data.hex()}})
        with self.assertRaisesRegex(planner.No, "no CRC|the loop is not proved to be that"):
            planner.crc_fold(r)
        r, facts = planner.filled(regions.RegionContract(c), {key: {**x, "bytes": x["bytes"][2:]}})
        self.assertIsNone(facts)
        self.assertIsNone(r.contract["globals"][0]["bytes"])


# -- Val-2 -------------------------------------------------------------------------------------------------------------------

CRCXX_RS = """
use crcxx::{crc16, crc32, crc64};
use std::slice::from_raw_parts;
static CRC32C: crc32::Crc<crc32::LookupTable256xN<16>> = crc32::Crc::<crc32::LookupTable256xN<16>>::new(&crc32::catalog::CRC_32_ISCSI);
static CRC64: crc64::Crc<crc64::LookupTable256xN<8>> = crc64::Crc::<crc64::LookupTable256xN<8>>::new(&crc64::catalog::CRC_64_XZ);
static CRC16: crc16::Crc<crc16::LookupTable256> = crc16::Crc::<crc16::LookupTable256>::new(&crc16::catalog::CRC_16_IBM_3740);
static CRC32B: crc32::Crc<crc32::LookupTable256> = crc32::Crc::<crc32::LookupTable256>::new(&crc32::catalog::CRC_32_BZIP2);
#[no_mangle] pub unsafe extern "C" fn sliced32(p: *const u8, n: usize, _: u64) -> u64 { CRC32C.compute(from_raw_parts(p, n)) as u64 }
#[no_mangle] pub unsafe extern "C" fn sliced64(p: *const u8, n: usize, _: u64) -> u64 { CRC64.compute(from_raw_parts(p, n)) }
#[no_mangle] pub unsafe extern "C" fn frame16(p: *const u8, n: usize, _: u64) -> u64 { CRC16.compute(from_raw_parts(p, n)) as u64 }
#[no_mangle] pub unsafe extern "C" fn frame32(p: *const u8, n: usize, _: u64) -> u64 { CRC32B.compute(from_raw_parts(p, n)) as u64 }
"""


class Val2(unittest.TestCase):
    """The CRCs of `crc_sliced` (16 and 8 tables) and `crc_frames` (one table), as val2_bench.py sets them up, from the pinned sources."""

    @classmethod
    def setUpClass(cls):
        import val2_bench  # noqa: F401  from here on corpus.py knows the crates of Val-2
        cls.d = d = folder("val2")
        try:
            bench_x86.rb.export("crcxx", d / "crcxx")
        except Exception as e:
            raise unittest.SkipTest(f"no sources of crcxx: {e}") from e
        cls.source = d / "loops.rs"
        cls.source.write_text(CRCXX_RS)
        # Its functions are generic or inline, so all of their code is made in the second crate.
        base.run(["rustc", "--edition=2021", "-Cpanic=abort", "-Copt-level=3", "--cap-lints=allow", "--crate-type=rlib", "--crate-name=crcxx", d / "crcxx/src/lib.rs", "-o", d / "libcrcxx.rlib"])
        cls.flags = ("-Ctarget-cpu=native", "--extern", f"crcxx={d / 'libcrcxx.rlib'}")
        cls.plain = rustc(cls.source, d / "plain.so", *cls.flags, plugins=False)
        cls.entries, cls.evidence, cls.refused = planned(cls.source, d, *cls.flags)

    def test_all_four_are_lowered_and_right(self):
        got = {}
        for e in self.entries:
            got.setdefault(e["function"], set()).add((e["kind"], e.get("width"), e.get("order"), e.get("poly"), e["min"]))
        self.assertIn(("crc_fold", 32, "lsb", "82f63b78", 4), got["sliced32"], self.refused)
        self.assertIn(("crc_fold", 64, "lsb", "c96c5795d7870f42", 8), got["sliced64"], self.refused)
        self.assertEqual(got["frame16"], {("crc_fold", 16, "msb", "1021", 64)})
        self.assertEqual(got["frame32"], {("crc_fold", 32, "msb", "4c11db7", 64)})
        so, said = lowered(self.source, self.d, self.entries, *self.flags)
        self.assertEqual({a for s in said.values() for a, _ in s}, {"lowered"}, said)
        ones32, ones64 = (1 << 32) - 1, (1 << 64) - 1
        lib, rng = ctypes.CDLL(str(so)), random.Random(3)
        for name, (w, lsb, poly, _), start, end in (("sliced32", CRC32C, ones32, ones32), ("sliced64", XZ, ones64, ones64), ("frame32", BZIP2, ones32, ones32), ("frame16", (16, False, 0x1021, 0x29B1), 0xFFFF, 0)):
            self.assertRegex(code(so, name), r"pclmul\w+ ymm")
            f = getattr(lib, name)
            f.restype, f.argtypes = ctypes.c_uint64, [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint64]
            for data in (CHECK, rng.randbytes(260), rng.randbytes(700)):
                self.assertEqual(f(data, len(data), 0), crc_of(data, start, poly, w, lsb) ^ end, name)
            self.assertGreater(base.exact_crc((self.plain, so, name, 1)), 4000)


# -- alignment ---------------------------------------------------------------------------------------------------------------

class Aligned(unittest.TestCase):
    def tearDown(self):
        bench_x86.align64(False)

    def test_both_sides_get_the_flag_or_neither(self):
        for flavour in bench_x86.FLAVOURS:
            for on in (True, False):
                bench_x86.align64(on)
                self.assertEqual({bench_x86.ALIGN64 in bench_x86.flags(arm, flavour) for arm in ("plain", "pare", "safe", "all", "survey")}, {on})

    def test_functions_start_at_multiples_of_64(self):
        d = folder("aligned")
        (d / "loops.rs").write_text(SMALL_RS)
        at = {}
        for on in (True, False):
            bench_x86.align64(on)
            flags = bench_x86.flags("plain", "wall").replace("-C ", "-C").replace("--cap-lints allow", "").split()
            so = rustc(d / "loops.rs", d / f"{on}.so", *flags, plugins=False)
            names = base.run(["nm", so]).stdout
            at[on] = {f: int(re.search(rf"^(\w+) T {f}$", names, re.M)[1], 16) % 64 for f in KINDS}
        self.assertEqual(set(at[True].values()), {0})
        self.assertNotEqual(set(at[False].values()), {0})

    def test_programs_of_two_kinds_are_not_timed_against_each_other(self):
        d, keep = folder("mixed"), bench_x86.OUT
        try:
            bench_x86.OUT = d
            for arm, on in (("plain", True), ("pare", False)):
                (d / "train/wall" / f"target-{arm}").mkdir(parents=True)
                (d / "train/wall" / f"target-{arm}/aligned").write_text(str(on))
            for on in (True, False):
                bench_x86.align64(on)
                with self.assertRaisesRegex(SystemExit, "align64"):
                    bench_x86.timing("train", 1, names=[])
        finally:
            bench_x86.OUT = keep


if __name__ == "__main__":
    os.environ.setdefault("PARE_BUILD_JOBS", "1")
    unittest.main(verbosity=2)

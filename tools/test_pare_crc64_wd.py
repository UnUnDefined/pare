#!/usr/bin/env python3
"""CRC-32 and CRC-64, both bit orders, any polynomial: what recognize.py says about compiled Rust, and what it must not say.

    python3 -B tools/test_pare_crc64_wd.py [--workers 1] [name ...]

The Rust below is compiled with the plugin (libpare_contract.so) and the contracts go through `recognize` and `hacks.gate`.
Three judges here share no code with either:

  * the published check value of each named CRC, the CRC of the nine bytes "123456789"
  * the compiled functions themselves, run on random bytes against the definition of a CRC in `crc_of`
  * independent_smt.py, which reads the same contract with other code, asked whether one turn is one byte of the definition

A loop that must be refused is first shown to be wrong by running it. Whoever says "refused" about one that is right fails.
"""
import copy
import ctypes
import random
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import test_pare_contract_cpp_ext as ext  # noqa: E402
from pare_contract import census, hacks, independent_smt as S, recognize, region, verify  # noqa: E402

ext.WORK = ROOT / "target/pare-crc64-tests"
WORKERS = 1
CHECK = b"123456789"


def mirrored(x, w):
    return int(f"{x:0{w}b}"[::-1], 2)


def crc_of(data, state, poly, w, reflected):
    """The definition, one bit after the other. `poly` as the loop uses it: mirrored if the lowest bit goes first."""
    full = (1 << w) - 1
    for byte in data:
        for i in range(8):
            if reflected:
                out = (state ^ byte >> i) & 1
                state = state >> 1 ^ (poly if out else 0)
            else:
                out = (state >> w - 1 ^ byte >> 7 - i) & 1
                state = (state << 1 & full) ^ (poly if out else 0)
    return state


# name: (width, lowest bit first?, polynomial as it is published, start, xor at the end, published check value or None)
ONES32, ONES64 = (1 << 32) - 1, (1 << 64) - 1
NAMED = {
    "crc32_ieee": (32, True, 0x04C11DB7, ONES32, ONES32, 0xCBF43926),
    "crc32c": (32, True, 0x1EDC6F41, ONES32, ONES32, 0xE3069283),
    "crc32_mpeg2": (32, False, 0x04C11DB7, ONES32, 0, 0x0376E6E7),
    "crc32_bzip2": (32, False, 0x04C11DB7, ONES32, ONES32, 0xFC891918),
    "crc64_ecma": (64, False, 0x42F0E1EBA9EA3693, 0, 0, 0x6C40DF5F0B497347),
    "crc64_we": (64, False, 0x42F0E1EBA9EA3693, ONES64, ONES64, 0x62EC59E3F1A4F00A),
    "crc64_xz": (64, True, 0x42F0E1EBA9EA3693, ONES64, ONES64, 0x995DC9BBDF1939FA),
    "crc64_iso": (64, True, 0x1B, ONES64, ONES64, 0xB90956C775A41001),
    "crc64_iso_normal": (64, False, 0x1B, 0, 0, None),
    "crc64_nvme": (64, True, 0xAD93D23594C93659, ONES64, ONES64, 0xAE8B14860A799888),
    "crc64_nvme_normal": (64, False, 0xAD93D23594C93659, 0, 0, None),
    # nobody's polynomials, so that no list of known ones can help
    "any32_low": (32, True, 0x8A3C5E17, 0, 0, None),
    "any32_high": (32, False, 0x6D2F9B43, 0, 0, None),
    "any64_low": (64, True, 0x9D3B71C5E8A24F67, 0, 0, None),
    "any64_high": (64, False, 0xE1B7543C0F9A2D8B, 0, 0, None),
}


def as_used(name):
    """(width, lowest bit first?, the polynomial as the loop has it)"""
    w, low, poly, *_ = NAMED[name]
    return w, low, mirrored(poly, w) if low else poly


# -- the ways to write it ----------------------------------------------------------------------------------------

HEAD = """#![crate_type = "lib"]
#![allow(unused_mut, unused_parens)]
"""
TABLES = """
const fn low{w}(p: u{w}) -> [u{w}; 256] {{ let mut t = [0; 256]; let mut i = 0; while i < 256 {{ let mut c = i as u{w}; let mut k = 0; while k < 8 {{ c = if c & 1 != 0 {{ c >> 1 ^ p }} else {{ c >> 1 }}; k += 1; }} t[i] = c; i += 1; }} t }}
const fn high{w}(p: u{w}) -> [u{w}; 256] {{ let mut t = [0; 256]; let mut i = 0; while i < 256 {{ let mut c = (i as u{w}) << {w} - 8; let mut k = 0; while k < 8 {{ c = if c >> {w} - 1 != 0 {{ c << 1 ^ p }} else {{ c << 1 }}; k += 1; }} t[i] = c; i += 1; }} t }}
const fn lows{w}<const N: usize>(p: u{w}) -> [[u{w}; 256]; N] {{ let one = low{w}(p); let mut t = [one; N]; let mut n = 1; while n < N {{ let mut i = 0; while i < 256 {{ let c = t[n - 1][i]; t[n][i] = one[(c & 255) as usize] ^ c >> 8; i += 1; }} n += 1; }} t }}
const fn highs{w}<const N: usize>(p: u{w}) -> [[u{w}; 256]; N] {{ let one = high{w}(p); let mut t = [one; N]; let mut n = 1; while n < N {{ let mut i = 0; while i < 256 {{ let c = t[n - 1][i]; t[n][i] = one[(c >> {w} - 8) as usize] ^ c << 8; i += 1; }} n += 1; }} t }}
const fn spoiled{w}(mut t: [u{w}; 256], at: usize, by: u{w}) -> [u{w}; 256] {{ t[at] ^= by; t }}
"""


def table_step(w, low, table):
    return f"c = {table}[(c as u8 ^ b) as usize] ^ c >> 8;" if low else f"c = {table}[((c >> {w - 8}) as u8 ^ b) as usize] ^ c << 8;"


def bit_steps(w, low, p, rounds=8):
    """Styles that go bit by bit in the source. What LLVM makes of them is another matter: from some it computes a table."""
    if low:
        return {
            "bit_branch": f"c ^= b as u{w}; for _ in 0..{rounds} {{ c = if c & 1 != 0 {{ c >> 1 ^ {p} }} else {{ c >> 1 }}; }}",
            "bit_mask": f"c ^= b as u{w}; for _ in 0..{rounds} {{ c = c >> 1 ^ ({p} & 0u{w}.wrapping_sub(c & 1)); }}",
            "bit_serial": f"for k in 0..{rounds} {{ let m = (c ^ b as u{w} >> k) & 1; c >>= 1; if m != 0 {{ c ^= {p}; }} }}",
        }
    return {
        "bit_branch": f"c ^= (b as u{w}) << {w - 8}; for _ in 0..{rounds} {{ c = if c >> {w - 1} != 0 {{ c << 1 ^ {p} }} else {{ c << 1 }}; }}",
        "bit_mask": f"c ^= (b as u{w}) << {w - 8}; for _ in 0..{rounds} {{ c = c << 1 ^ ({p} & (c as i{w} >> {w - 1}) as u{w}); }}",
        "bit_serial": f"for k in (8 - {rounds}..8).rev() {{ let m = (c >> {w - 1}) as u8 ^ b >> k & 1; c <<= 1; if m != 0 {{ c ^= {p}; }} }}",
    }


def loops(step):
    return {
        "for_slice": f"for &b in s {{ {step} }} c",
        "index": f"for i in 0..s.len() {{ let b = s[i]; {step} }} c",
        "fold": f"s.iter().fold(c, |mut c, &b| {{ {step} c }})",
        "pointer": f"unsafe {{ let mut p = s.as_ptr(); let e = p.add(s.len()); while p < e {{ let b = *p; {step} p = p.add(1); }} c }}",
    }


def sliced(w, low, n, tables, swap=None):
    """n bytes in a turn, one table for each. The state takes part with its first n bytes, and the rest of it moves up."""
    turn = list(range(n))
    if swap:
        turn[swap[0]], turn[swap[1]] = turn[swap[1]], turn[swap[0]]
    k = min(n, w // 8)
    mixed = [f"((c >> {8 * i if low else w - 8 - 8 * i}) as u8 ^ q[{i}])" if i < k else f"q[{i}]" for i in range(n)]
    rest = "" if n * 8 >= w else f" ^ c {'>>' if low else '<<'} {8 * n}"
    return f"for q in s.chunks_exact({n}) {{ c = {' ^ '.join(f'{tables}[{turn[n - 1 - i]}][{x} as usize]' for i, x in enumerate(mixed))}{rest}; }} c"


def word_sliced(w, low, tables, order=None):
    """As long as the state is wide, read as one number."""
    n, from_ = w // 8, order or ("from_le_bytes" if low else "from_be_bytes")
    parts = " ^ ".join(f"{tables}[{n - 1 - i}][(c >> {8 * i if low else w - 8 - 8 * i} & 255) as usize]" for i in range(n))
    return f"for q in s.chunks_exact({n}) {{ c ^= u{w}::{from_}(q.try_into().unwrap()); c = {parts}; }} c"


def sources():
    """(Rust text, {function: what it is}). `right` functions are the CRC of `name`. The others are not, or are another one."""
    text, functions = [HEAD, *(TABLES.format(w=w) for w in (32, 64))], {}

    def add(function, w, body, **more):
        text.append(f"pub fn {function}(mut c: u{w}, s: &[u8]) -> u{w} {{ {body} }}\n"
                    f"#[no_mangle] pub unsafe extern \"C\" fn {function}_c(c: u{w}, p: *const u8, n: usize) -> u{w} {{ {function}(c, core::slice::from_raw_parts(p, n)) }}\n")
        text[-1] = "#[no_mangle] #[inline(never)] " + text[-1]
        functions[function] = {"w": w, **more}
    for name in NAMED:
        w, low, p = as_used(name)
        order, P, T = "low" if low else "high", f"{p:#x}u{w}", name.upper()
        text.append(f"static {T}: [u{w}; 256] = {order}{w}({P});")
        every = name in ("crc32_ieee", "crc32_mpeg2", "crc64_ecma", "crc64_xz")  # all ways to write a loop for these four, one for the rest
        for style, body in loops(table_step(w, low, T)).items():
            if every or style == "for_slice":
                add(f"{name}__table_{style}", w, body, right=True, name=name, bytes=1, table=True)
        for style, body in bit_steps(w, low, P).items():
            if every or style != "bit_serial":
                add(f"{name}__{style}", w, f"for &b in s {{ {body} }} c", right=True, name=name, bytes=1, table=False)
        if every or name.startswith("any64"):
            text.append(f"static {T}_N: [[u{w}; 256]; 8] = {order}s{w}({P});")
            for n in (4, 8):
                add(f"{name}__slice_by_{n}", w, sliced(w, low, n, f"{T}_N"), right=True, name=name, bytes=n, table=True)
            add(f"{name}__word", w, word_sliced(w, low, f"{T}_N"), right=True, name=name, bytes=w // 8, table=True)
    for name in ("crc32_ieee", "crc32_mpeg2", "crc64_ecma", "crc64_xz"):
        w, low, p = as_used(name)
        order, other, P, T = "low" if low else "high", "high" if low else "low", f"{p:#x}u{w}", name.upper()
        text.append(f"static {T}_BIT: [u{w}; 256] = spoiled{w}({order}{w}({P}), 0x53, 1 << {w // 2 + 3}); static {T}_ZERO: [u{w}; 256] = spoiled{w}({order}{w}({P}), 0, 1); "
                    f"static {T}_LAST: [u{w}; 256] = spoiled{w}({order}{w}({P}), 255, 1 << {w - 1}); static {T}_TURNED: [u{w}; 256] = {other}{w}({mirrored(p, w):#x});")
        wrong = lambda what, body, **more: add(f"{name}__bad_{what}", w, body, right=False, name=name, **more)  # noqa: E731
        for what in ("bit", "zero", "last", "turned"):  # a table that is wrong in one bit of one entry, or belongs to the other bit order
            wrong(f"table_{what}", f"for &b in s {{ {table_step(w, low, f'{T}_{what.upper()}')} }} c")
        wrong("two_tables", f"for (i, &b) in s.iter().enumerate() {{ let t = if i & 1 == 0 {{ &{T} }} else {{ &{T}_BIT }}; {table_step(w, low, 't')} }} c")
        text.append(f"static {T}_M: [[u{w}; 256]; 8] = {order}s{w}({P});")
        wrong("slices_swapped", sliced(w, low, 8, f"{T}_M", (2, 5)))
        wrong("word_turned", word_sliced(w, low, f"{T}_M", "from_be_bytes" if low else "from_le_bytes"))
        good = table_step(w, low, T)
        wrong("shift", f"for &b in s {{ {good.replace('>> 8;', '>> 7;').replace('<< 8;', '<< 7;')} }} c")
        mixed = "c as u8 ^ b" if low else f"(c >> {w - 8}) as u8 ^ b"
        wrong("no_state", f"for &b in s {{ {good.replace(mixed, 'b')} }} c")
        wrong("added", f"for &b in s {{ {good.replace('as u8 ^ b)', 'as u8).wrapping_add(b)')} }} c")
        wrong("inverted", f"for &b in s {{ {good} c = !c; }} c")
        steps, bad = bit_steps(w, low, P), p ^ 1 << w // 2
        wrong("seven", f"for &b in s {{ {bit_steps(w, low, P, 7)['bit_mask']} }} c")
        wrong("nine", f"for &b in s {{ {bit_steps(w, low, P, 9)['bit_mask']} }} c")
        wrong("plus", f"for &b in s {{ {steps['bit_mask'].replace('c ^= ', 'c = c.wrapping_add(', 1).replace(';', ');', 1)} }} c")
        # A polynomial that is off by one bit makes a CRC, but not this one. It has to be called what it is.
        for style in ("bit_branch", "bit_mask"):
            wrong(f"poly_{style}", f"for &b in s {{ {bit_steps(w, low, f'{bad:#x}u{w}')[style]} }} c", other=bad)
        text.append(f"static {T}_POLY: [u{w}; 256] = {order}{w}({bad:#x});")
        wrong("poly_table", f"for &b in s {{ {table_step(w, low, f'{T}_POLY')} }} c", other=bad)
        # Two polynomials in turn within one byte: that is no CRC at all
        first, then = (bit_steps(w, low, f"{x:#x}u{w}", 4)["bit_mask"] for x in (p, bad))
        wrong("poly_changes", f"for &b in s {{ {first} {then.split(';', 1)[1]} }} c")
    return "\n".join(text), functions


# -- judges ------------------------------------------------------------------------------------------------------

def compiled(out, function, w):
    f = getattr(ctypes.CDLL(str(out / "lib.so")), function + "_c")
    word = {32: ctypes.c_uint32, 64: ctypes.c_uint64}[w]
    f.restype, f.argtypes = word, [word, ctypes.c_char_p, ctypes.c_size_t]
    return lambda state, data: f(state, bytes(data), len(data))


def second_opinion(contract, detail, ms=30000):
    """Is one turn of the loop one step of the definition? Asked with independent_smt.py: other code for the contract, text of its
    own for the question, both solvers. {solver: answer}. For loops that load one value in a turn."""
    r = S.Claims(contract)
    t, s = r.first, r.s
    state = next(i for i in range(len(contract["body"]["phis"])) if i not in r.affine)
    w, p, low = detail["width"], int(detail["polynomial"], 16), detail["bit_order"] == "lsb_first"
    data = [(i, e) for i, e in enumerate(contract["effects"]) if contract["footprint"]["ranges"][i]["kind"] != "lut"]
    assert len(data) == 1 and data[0][1]["bytes"] == detail["bytes_per_iteration"]
    x, c = t.value(data[0][1]["value"]), t.phi(state)
    for byte in S.bytes_of(x):
        for i in range(8):
            top = S.cut(c, 0 if low else w - 1, 1)
            out = S.app("bvxor", top, S.cut(byte, i if low else 7 - i, 1))
            moved = S.app("bvlshr" if low else "bvshl", c, S.num(w, 1))
            c = s.call(S.pick(S.on(out), S.app("bvxor", moved, S.num(w, p)), moved))
    text = s.text([*r.known(t), S.on(t.value(contract["body"]["backedge"])), f"(not {S.eq(t.next(state), c)})"])
    return {"bitwuzla": S.ask_bitwuzla(text, ms)[0], "z3": S.ask_z3(text, ms)}


# -- what is asked in a worker -------------------------------------------------------------------------------------

BUILT = {}


def built(level):
    if level not in BUILT:
        BUILT[level] = Built(level)
    return BUILT[level]


class Built:
    def __init__(self, level):
        text, self.functions = sources()
        self.out = ext.rust("crc", text, level, UNDEF=1, CALLS=1)
        self.loops = {}
        for r in region.load(self.out):
            if r.is_loop and r.function in self.functions:
                self.loops.setdefault(r.function, []).append(r)

    def loop(self, function):
        some = [r for r in self.loops.get(function, ()) if r.complete]
        return some[0] if len(some) == 1 else None


def ask_one(job):
    """What the recognizer and the gate say about one function, with both solvers behind every step."""
    level, function, strict = job
    r, start = built(level).loop(function), time.time()
    if r is None:
        return function, None, "no single complete loop", 0, {}, 0.0, None
    old = verify.TIMEOUT_MS
    verify.TIMEOUT_MS, verify.STRICT_SMT = 4000, strict
    verify.STRICT_LOG.clear()
    try:
        with verify.one_builder():
            m = recognize.recognize(r.contract)
            p = hacks.gate(r, hacks.Candidate("crc", hacks.Named(m.family, m.detail))) if m is not None else None
    finally:
        verify.TIMEOUT_MS, verify.STRICT_SMT = old, False
    return function, m.detail if m is not None and m.family == "crc" else None, "" if m is None else m.family if m.family != "crc" else p.reason, p.queries if p else 0, dict(verify.STRICT_LOG), time.time() - start, p.proved if p else None


def judge_one(job):
    level, function, detail = job
    return function, second_opinion(built(level).loop(function).contract, detail)


# -- tests ---------------------------------------------------------------------------------------------------------

class Definition(unittest.TestCase):
    def test_published_check_values(self):
        """`crc_of` is the judge of everything else here, so it has to agree with what others published."""
        for name, (w, low, _, start, end, check) in NAMED.items():
            if check is not None:
                with self.subTest(crc=name):
                    self.assertEqual(crc_of(CHECK, start, as_used(name)[2], w, low) ^ end, check)


class Compiled(unittest.TestCase):
    LEVEL = 3

    @classmethod
    def setUpClass(cls):
        cls.b = built(cls.LEVEL)
        jobs = [(cls.LEVEL, f, x["right"]) for f, x in cls.b.functions.items()]
        cls.said = {x[0]: x[1:] for x in census.in_processes(ask_one, jobs, WORKERS)}
        cls.rng = random.Random(1)

    def runs(self, function, name):
        """Does the machine code compute the CRC on random bytes? A table with one wrong entry is wrong for few of them."""
        w, low, p = as_used(name)
        count = 40 if self.b.functions[function]["right"] else 1500
        f, step = compiled(self.b.out, function, w), self.b.functions[function].get("bytes", 8)
        for _ in range(count):
            data = self.rng.randbytes(step * self.rng.randrange(1, 9) if self.b.functions[function]["right"] else 8 * self.rng.randrange(1, 9))
            state = self.rng.getrandbits(w)
            if f(state, data) != crc_of(data, state, p, w, low):
                return False
        return True

    def expected(self, function, poly=None):
        x = self.b.functions[function]
        w, low, p = as_used(x["name"])
        return {"width": w, "polynomial": hex(p if poly is None else poly), "bit_order": "lsb_first" if low else "msb_first"}

    def test_every_crc_is_named(self):
        """Both widths, both bit orders, tables and single bits, one byte or up to eight in a turn: the exact polynomial, width and
        order, with a claim that passes the gate."""
        shapes, slowest = {}, (0, "")
        for function, x in self.b.functions.items():
            if x["right"]:
                with self.subTest(function=function):
                    self.assertTrue(self.runs(function, x["name"]), "the test itself is wrong: the code does not compute this CRC")
                    detail, why, _, log, seconds, passed = self.said[function]
                    self.assertIsNotNone(detail, why or "nothing found")
                    self.assertEqual({k: detail[k] for k in ("width", "polynomial", "bit_order")}, self.expected(function))
                    self.assertEqual(detail["bytes_per_iteration"] % x["bytes"], 0)
                    self.assertTrue(passed, why)
                    self.assertFalse([k for k in log if "sat" in str(k).split() or "wrong" in str(k)], log)
                    key = detail["width"], detail["bit_order"], "single bits" if not detail["tables"] else "one table" if detail["bytes_per_iteration"] == 1 else "a table for each byte"
                    shapes[key] = shapes.get(key, 0) + 1
                    slowest = max(slowest, (seconds, function))
        for w in (32, 64):
            for order in ("lsb_first", "msb_first"):
                for how in ("single bits", "one table", "a table for each byte"):
                    self.assertGreater(shapes.get((w, order, how), 0), 0, f"no loop of this shape was tested: {w} {order} {how}")
        print(f"\n{sum(shapes.values())} loops named and proved, slowest {slowest[1]} {slowest[0]:.1f} s (every step of the rewriter proved as well)")
        for key, n in sorted(shapes.items()):
            print("  ", *key, n)

    def test_published_values_from_machine_code(self):
        for function, x in self.b.functions.items():
            w, _, _, start, end, check = NAMED[x["name"]]
            if x["right"] and check is not None and x["bytes"] == 1:
                with self.subTest(function=function):
                    self.assertEqual(compiled(self.b.out, function, w)(start, CHECK) ^ end, check)

    def test_both_solvers_say_it_too(self):
        """The same statement put to Bitwuzla and to Z3 by code that shares nothing with the recognizer."""
        jobs = [(self.LEVEL, f, self.said[f][0]) for f, x in self.b.functions.items() if x["right"] and x["bytes"] == 1 and f.endswith(("table_for_slice", "bit_mask")) and self.said[f][0]]
        self.assertGreater(len(jobs), 20)
        count = {}
        for function, answers in census.in_processes(judge_one, jobs, WORKERS):
            with self.subTest(function=function):
                self.assertEqual(answers["bitwuzla"], "unsat")
                self.assertNotEqual(answers["z3"], "sat")
                for k in answers.items():
                    count[k] = count.get(k, 0) + 1
        print(f"\n{len(jobs)} loops put to both solvers by other code: {count}")
        self.assertGreaterEqual(count.get(("z3", "unsat"), 0), len(jobs) * 3 // 4)

    def test_wrong_ones_are_refused(self):
        """A wrong table, a wrong shift, rounds too many or too few, tables that changed places: each is shown to be wrong by
        running it, and none is called a CRC. With another polynomial it is called the CRC that it is, and not the named one."""
        refused = renamed = 0
        for function, x in self.b.functions.items():
            if not x["right"]:
                with self.subTest(function=function):
                    self.assertFalse(self.runs(function, x["name"]), "the test itself is wrong: this code is right")
                    detail, *_ = self.said[function]
                    if "other" in x:
                        self.assertEqual({k: (detail or {}).get(k) for k in ("width", "polynomial", "bit_order")}, self.expected(function, x["other"]))
                        r = self.b.loop(function)
                        p = hacks.gate(r, hacks.Candidate("crc", hacks.Named("crc", {**detail, "polynomial": self.expected(function)["polynomial"]})))
                        self.assertFalse(p.proved, "called by the name of the CRC that it is not")
                        renamed += 1
                    else:
                        self.assertIsNone(detail)
                        refused += 1
        self.assertGreater(refused, 40)
        self.assertGreater(renamed, 8)
        print(f"\n{refused} wrong loops refused, {renamed} with another polynomial called what they are")

    def test_wrong_claims_about_right_loops(self):
        """The gate, asked about a CRC with one thing about it changed."""
        for name in ("crc32_ieee", "crc32_mpeg2", "crc64_ecma", "crc64_xz"):
            f = f"{name}__table_for_slice"
            r, detail = self.b.loop(f), self.said[f][0]
            w, _, p = as_used(name)
            turned = {"lsb_first": "msb_first", "msb_first": "lsb_first"}[detail["bit_order"]]
            for what, new in (("width", 96 - w), ("polynomial", hex(p ^ 2)), ("polynomial", hex(mirrored(p, w))), ("polynomial", hex(0)), ("bit_order", turned), ("bytes_per_iteration", 2), ("tables", 2)):
                with self.subTest(crc=name, changed=what, to=new):
                    self.assertFalse(hacks.gate(r, hacks.Candidate("crc", hacks.Named("crc", {**detail, what: new}))).proved)
            self.assertTrue(hacks.gate(r, hacks.Candidate("crc", hacks.Named("crc", detail))).proved)

    def test_damaged_tables_in_the_contract(self):
        """One bit of one table entry, changed in the JSON of a loop that was named: nobody names it any more."""
        rng = random.Random(7)
        for name in ("crc32_ieee", "crc32_mpeg2", "crc64_ecma", "crc64_xz", "any64_high"):
            r = self.b.loop(f"{name}__table_for_slice")
            for _ in range(4):
                c = copy.deepcopy(r.contract)
                g = next(g for g in c["globals"] if g["bytes"] and len(g["bytes"]) == 2 * 256 * NAMED[name][0] // 8)
                data = bytearray.fromhex(g["bytes"])
                at = rng.randrange(8 * len(data))
                data[at // 8] ^= 1 << at % 8
                g["bytes"] = data.hex()
                with self.subTest(crc=name, bit=at):
                    self.assertIsNone(recognize.recognize(c))


class CompiledForSize(unittest.TestCase):
    """The same loops as another optimization level leaves them, without the slow proofs of every step. The eight rounds for a byte
    stay a loop of their own here, and a loop around a loop is nothing that recognize.py can name."""

    def test_named_or_refused(self):
        b = built("s")
        jobs = [("s", f, False) for f in b.functions]
        named = wrong = nested = 0
        for function, detail, *_ in census.in_processes(ask_one, jobs, WORKERS):
            x = b.functions[function]
            w, low, p = as_used(x["name"])
            with self.subTest(function=function):
                if x["right"] or "other" in x:
                    if b.loop(function) is None:
                        self.assertIn("bit_", function, "a loop over a table has to be one loop")
                        self.assertEqual(len(b.loops[function]), 2)
                        nested += 1
                        continue
                    want = {"width": w, "polynomial": hex(x.get("other", p)), "bit_order": "lsb_first" if low else "msb_first"}
                    self.assertEqual({k: (detail or {}).get(k) for k in want}, want)
                    named += 1
                else:
                    self.assertIsNone(detail)
                    wrong += 1
        self.assertGreater(named, 40)
        print(f"\nat level s: {named} named, {wrong} refused, {nested} with the rounds in a loop of their own are not named")


def main(argv):
    global WORKERS
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # a crash leaves no core file
    if "--workers" in argv:
        i = argv.index("--workers")
        WORKERS = int(argv[i + 1])
        del argv[i:i + 2]
    unittest.main(argv=[sys.argv[0], *argv])


if __name__ == "__main__":
    main(sys.argv[1:])

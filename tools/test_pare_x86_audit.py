#!/usr/bin/env python3
"""Tests of `pare_x86_audit`. Every check has to accept what is right and refuse what was broken on purpose.

    python3 -B tools/test_pare_x86_audit.py [Class ...]

    Instructions   what binary_check.py adds to x86sem.py, against this processor
    Written        small Rust functions, compiled here with the plugin: every single bit of their code turned over
    RealCode       functions of Train crates: contract against machine code, by running and by proof, and damaged copies
    Isa            isa.py against the processor and x86-model, and broken definitions
    Preconditions  kernels against real loops, and loops that a kernel must not replace

The first run compiles six Train crates into target/x86-audit (cargo -j2). At most two workers at any time. About three
minutes; classes or single tests can be named to run less.
"""
import collections
import ctypes
import os
import subprocess
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

from pare_contract import census, isa, recognize, schema, verify  # noqa: E402
from pare_x86_audit import binary_check as B, isa_x86model_check as I, precondition_audit as P  # noqa: E402

CRATES = ("httparse", "semver", "rust-snappy", "fdeflate", "num-bigint", "crc32fast")
before = {}


def setUpModule():
    census.isolate()
    verify.TIMEOUT_MS = 10000
    before.update({c: census.dirty(census.checkout(c)) for c in CRATES})
    for name in CRATES:
        if not B.ready(name):
            B.build(name)
    B.native_library()


def tearDownModule():
    after = {c: census.dirty(census.checkout(c)) for c in CRATES}
    assert after == before == dict.fromkeys(CRATES, ""), f"a Train checkout is dirty: {after}"


def each(fn, jobs):
    """[(job, result)], two processes at a time. A process that dies twice is a failure."""
    out = list(B.in_children(fn, list(jobs)))
    dead = [j for j, r in out if r == B.CRASHED]
    if dead:
        raise AssertionError(f"these jobs crashed twice: {dead}")
    return out


# -- the executor -------------------------------------------------------------------------------------------

class Instructions(unittest.TestCase):
    def test_added_instructions_agree_with_the_processor(self):
        (_, r), = each(lambda _: B.check_forms(40), [0])
        self.assertEqual((r["mismatches"], r["untested"]), ([], []))
        self.assertGreater(r["instructions"], 400)
        self.assertGreater(r["runs"], 8000)


# -- functions written for this ------------------------------------------------------------------------------

LEAVES = """
#[no_mangle] pub fn mix(a: u64, b: u64) -> u64 { (a ^ (b << 13)).wrapping_add(0x9E3779B97F4A7C15) ^ (a >> 7) }
#[no_mangle] pub fn clamp(x: i32, lo: i32, hi: i32) -> i32 { if x < lo { lo } else if x > hi { hi } else { x } }
#[no_mangle] pub fn checked(a: u32, b: u32) -> Option<u32> { a.checked_add(b) }
#[no_mangle] pub fn wide(a: u128, b: u64) -> u128 { a.wrapping_add(b as u128) }
#[no_mangle] pub fn hex(x: u8) -> Option<u8> { match x { b'0'..=b'9' => Some(x - b'0'), b'a'..=b'f' => Some(x - b'a' + 10), _ => None } }
#[no_mangle] pub fn at(p: &[u8], i: usize) -> u8 { p[i] }
#[no_mangle] pub fn swap_in(p: &mut [u32; 4], v: u32) -> u32 { let old = p[2]; p[2] = v ^ p[1]; old }
"""


class Written(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.targets = {t.name: t for t in B.compile_text("leaves", LEAVES)}

    def test_all_are_proved(self):
        self.assertEqual(sorted(self.targets), sorted("mix clamp checked wide hex at swap_in".split()))
        for name, r in each(lambda n: B.check(self.targets[n], 64), self.targets):
            with self.subTest(function=name):
                self.assertEqual((r["run"]["status"], r["run"]["samples"], r["proof"]["status"]), ("agrees", 64, "proved"), r)
        # `at` panics on some of these inputs, and the contract panics on the same ones
        self.assertGreater(B.check(self.targets["at"], 64, proof=False)["run"]["panics"], 0)

    def test_every_bit_of_the_code(self):
        """Nothing slips through: a damaged function is caught, or both solvers say that the damage has no effect, and then
        running it has to agree."""
        def one(job):
            name, place = job
            t = self.targets[name]
            code = bytearray(t.image.elf.code(name)[1])
            code[place // 8] ^= 1 << place % 8
            r = B.check(t, 24, 10, code=bytes(code), run=not any(x in code and x not in t.image.elf.code(name)[1] for x in B.DANGEROUS))
            return B.verdict(r), r["proof"].get("why", "")
        jobs = [(n, i) for n in ("mix", "at", "swap_in") for i in range(8 * len(self.targets[n].image.elf.code(n)[1]))]
        seen = collections.Counter()
        for job, (verdict, why) in each(one, jobs):
            seen[verdict] += 1
            self.assertNotIn(verdict, ("CONTRADICTION", "undecided"), (job, why))
        caught = seen["caught by both"] + seen["caught by the proof"] + seen["caught by running it"]
        print(f"\n  {len(jobs)} one-bit changes: {dict(seen)}")
        self.assertGreater(seen["caught by both"], len(jobs) // 2)
        self.assertGreater(caught, len(jobs) * 3 // 4)

    def test_a_chosen_bit_and_a_chosen_operator(self):
        """A subtle change each, and the proof has to say `refuted`: not unsupported, not open."""
        t = self.targets["clamp"]
        at, code = t.image.elf.code("clamp")
        cmov = next(i for i in B.iced.Decoder(64, code, ip=at) if "CMOV" in B.X.MNEMONIC[i.mnemonic])
        bad = bytearray(code)
        bad[cmov.ip - at + cmov.len - 2] ^= 1  # cmovl <-> cmovge and so on
        r = B.check(t, 64, code=bytes(bad))
        self.assertEqual((r["run"]["status"], r["proof"]["status"]), ("differs", "refuted"), r)
        t = self.targets["checked"]
        changed = [B.damaged_contract(t.contract, B.random.Random(seed)) for seed in range(12)]
        got = collections.Counter(B.verdict(r) for _, r in each(lambda i: B.check(t, 64, contract=changed[i][0]), range(12)))
        self.assertNotIn("CONTRADICTION", got)
        self.assertGreaterEqual(got["caught by both"], 6, got)

    def test_the_proof_alone_sees_a_rare_difference(self):
        """One input in 2^64 gives another result. Made-up inputs do not find it, the solvers do."""
        good, bad = "#[no_mangle] pub fn f(x: u64) -> u64 { x ^ 5 }", "#[no_mangle] pub fn f(x: u64) -> u64 { if x == 0x123456789ABCDEF1 { 7 } else { x ^ 5 } }"
        (t,), (u,) = B.compile_text("rare_good", good), B.compile_text("rare_bad", bad)
        self.assertEqual(B.check(u, 64)["proof"]["status"], "proved")
        u.contract = t.contract  # the contract of one with the bytes of the other
        r = B.check(u, 64)
        self.assertEqual((r["run"]["status"], r["proof"]["status"]), ("agrees", "refuted"), r)


# -- Train crates ---------------------------------------------------------------------------------------------

class RealCode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.targets, cls.counts = B.distinct(CRATES)
        cls.rows = {i: r for i, r in each(lambda i: B.check(cls.targets[i], 32, 8), range(len(cls.targets)))}

    def test_machine_code_and_contract_agree(self):
        seen = {test: collections.Counter(r[test]["status"] for r in self.rows.values() if test in r) for test in ("run", "proof")}
        print(f"\n  {len(self.rows)} functions of {len(CRATES)} crates: {({k: dict(v) for k, v in seen.items()})}")
        for i, r in self.rows.items():
            with self.subTest(function=self.targets[i].name):
                self.assertNotIn(r["run"]["status"], ("differs", "crashed twice"), r["run"])
                self.assertNotEqual(r.get("proof", {}).get("status"), "refuted", r.get("proof"))
        self.assertGreaterEqual(seen["run"]["agrees"], 30)
        self.assertGreaterEqual(seen["proof"]["proved"], 12)
        self.assertGreater(sum(r["run"]["status"] == "agrees" for i, r in self.rows.items() if self.targets[i].contract["kind"] != "acyclic_function"), 5)  # loops too

    def damage(self, what, seeds):
        proved = [i for i, r in self.rows.items() if r.get("proof", {}).get("status") == "proved" and r["proof"]["seconds"] < 2]
        seen = collections.Counter()
        for (i, _), r in each(lambda j: B.mutate(self.targets[j[0]], j[1], what, 24, 8), [(i, s) for i in proved for s in range(seeds)]):
            seen[r["verdict"]] += 1
            self.assertNotEqual(r["verdict"], "CONTRADICTION", (self.targets[i].name, r))
        print(f"\n  {what}: {seen.total()} changes to {len(proved)} proved functions: {dict(seen)}")
        return seen

    def test_one_bit_of_the_code(self):
        seen = self.damage("code", 3)
        self.assertGreater(seen["caught by both"] + seen["caught by the proof"] + seen["caught by running it"], seen.total() * 2 // 3)
        self.assertGreater(seen["caught by both"], 10)

    def test_one_operator_of_the_contract(self):
        seen = self.damage("contract", 3)
        self.assertGreater(seen["caught by both"] + seen["caught by the proof"] + seen["caught by running it"], seen.total() // 2)
        self.assertGreater(seen["caught by the proof"] + seen["caught by both"], 10)


# -- isa.py ------------------------------------------------------------------------------------------------------

class Isa(unittest.TestCase):
    def test_every_definition_has_a_case(self):
        self.assertEqual({c.spec for c in I.CASES}, set(isa.SPECS))
        self.assertEqual(len(isa.SPECS), 55)
        self.assertTrue(all((len(c.asm) > 1) == (c.kind == I.IDIOM) for c in I.CASES))

    def test_against_the_processor(self):
        got = I.against_cpu(I.CASES, isa.SPECS, 300)
        self.assertEqual({k: v for k, v in got.items() if v}, {})
        self.assertEqual(len(got), sum(c.on_cpu for c in I.CASES))

    def test_against_x86_model(self):
        """All cases in the model. `antt-core` checks a part of them again, the command line does that for all."""
        again = ("pext_any", "pdep_any", "crc32_u8", "crc32_u32", "crc32_u64", "vpdpbusd", "vphminposuw", "vpmulhrsw", "vpshufb_lut16", "vpclmulqdq", "aesenc", "sha256rnds2")
        for core in (False, True):
            agreed, refused, result = I.against_model([c for c in I.CASES if (c.spec in again) == core], isa.SPECS, count=1, core=core)
            self.assertEqual({k: v for k, v in agreed.items() if v}, {})
            self.assertTrue(all(refused.values()), refused)  # the same claims with one wrong bit
            if core:
                self.assertTrue(result.passed)
                self.assertEqual(result.axioms, "none")

    def test_broken_definitions_are_refused(self):
        for name in ("popcnt", "pmaddubsw", "crc32"):
            specs, cases = I.broken(isa.SPECS, name), [c for c in I.CASES if c.spec == name]
            self.assertTrue(all(I.against_cpu(cases, specs, 5).values()), name)
        specs = {**isa.SPECS, "andn": lambda b, w, a: isa.SPECS["andn"](b, w, a[::-1])}  # the classic mistake: the other operand is negated
        cases = [c for c in I.CASES if c.name in ("andn", "bswap")]
        got = I.against_cpu(cases, specs, 50)
        self.assertTrue(got["andn"])
        self.assertIsNone(got["bswap"])
        agreed, _, _ = I.against_model(cases, specs, count=1, core=False)
        self.assertIsNotNone(agreed["andn"])
        self.assertIsNone(agreed["bswap"])


# -- preconditions ---------------------------------------------------------------------------------------------------

LOOPS = """
#[no_mangle] pub fn mac(d: &mut [u64], s: &[u64], m: u64) -> u64 { let mut c = 0; for (x, y) in d.iter_mut().zip(s) { let t = *y as u128 * m as u128 + *x as u128 + c as u128; *x = t as u64; c = (t >> 64) as u64; } c }
#[no_mangle] pub unsafe fn mac_onto_itself(p: *mut u64, n: usize, m: u64) -> u64 { if n < 4 { return 0 } let mut c = 0;
    for i in 0..n { let t = *p.add(i) as u128 * m as u128 + *p.add(i + 2) as u128 + c as u128; *p.add(i + 2) = t as u64; c = (t >> 64) as u64; } c }
#[no_mangle] pub unsafe fn mac_every_other(d: *mut u64, s: *const u64, n: usize, m: u64) -> u64 { let mut c = 0;
    for i in 0..n { let t = *s.add(2 * i) as u128 * m as u128 + *d.add(2 * i) as u128 + c as u128; *d.add(2 * i) = t as u64; c = (t >> 64) as u64; } c }
#[no_mangle] pub unsafe fn mac_somewhere(d: *mut u64, s: *const u64, n: usize, m: u64) -> u64 { let mut c = 0;
    for i in 0..n { let t = *s.add(i) as u128 * m as u128 + *d.add(i) as u128 + c as u128; *d.add(i) = t as u64; c = (t >> 64) as u64; } c }
#[no_mangle] pub unsafe fn shift_by_four(p: *mut u8, n: usize) { if n < 4 { return } for i in 0..n { let v = (p.add(8 * i) as *const u64).read_unaligned(); (p.add(8 * i + 4) as *mut u64).write_unaligned(v) } }
#[no_mangle] pub fn find(p: &[u8; 1000]) -> usize { let mut i = 0; while i < 1000 && p[i] != 0 && p[i] != 10 { i += 1 } i }
"""
SUM = dict(operation="y + x * m + carry", limb_bits=64, direction="up", stops_when_carry_is_zero=False)


class Preconditions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        B.compile_text("loops", LOOPS)
        cls.written = {c["metadata"]["function"]: c for c in schema.load(B.OUT / "text/loops/contracts").contracts if c["kind"] == "loop"}

    def real(self, crate, family, function, **detail):
        """The first loop of this family in a real function: (contract, match, audit)."""
        for name, c in P.regions([crate]):
            if function in c["metadata"]["demangled"] and any(m.family == family for _, _, m in recognize.guess(c)):
                m = recognize.recognize(c)
                if m and m.family == family and all(m.detail[k] == v for k, v in detail.items()):
                    return c, m, P.audit(c, m)
        self.fail(f"no {family} in {function}")

    def status(self, a, part):
        found = [n for n in a.needs if part in n.name]
        self.assertTrue(found, (part, [n.name for n in a.needs]))
        return {n.status for n in found}

    def test_limbs(self):
        """num-bigint: every hypothesis of the proof follows, and the kernel does what the loop does."""
        c, m, a = self.real("num-bigint", "limbs", "montgomery", operation="y + x * m + carry")
        self.assertTrue(a.fits(), a.needs)
        for part in ("2^47", "writable", "readable"):
            self.assertEqual(self.status(a, part), {P.PROVED}, part)
        self.assertEqual([n.name for n in a.guards() if not n.name.startswith("the processor")], [])
        compared, differ = P.rehearse(c, m, a, 40)
        self.assertGreater(compared, 20)
        self.assertEqual(differ, 0)

    def test_limbs_that_may_overlap(self):
        """With two plain pointers it needs a test. One limb apart the loop reads what it has just written, and the kernel has read it before."""
        c = self.written["mac_somewhere"]
        m = recognize.recognize(c)
        a = P.audit(c, m)
        self.assertTrue(a.fits(), a.needs)
        self.assertEqual([n.name for n in a.guards() if not n.name.startswith("the processor")], ["dst == src or the two are apart"])
        compared, differ = P.rehearse(c, m, a, 40)
        self.assertGreater(compared, 20)
        self.assertEqual(differ, 0)
        words, run = (ctypes.c_uint64 * 33)(*range(3, 36)), P._machine(a, m)
        want, carry = list(words), 0
        for i in range(32):
            t = want[i] * 7 + want[i + 1] + carry
            want[i + 1], carry = t % 2**64, t >> 64
        run({"src": ctypes.addressof(words), "dst": ctypes.addressof(words) + 8, "factor": 7, "carry": 0}, 32)
        self.assertNotEqual(list(words), want)

    def test_limbs_with_another_operation(self):
        _, _, a = self.real("num-bigint", "limbs", "sub2", operation="x - y - borrow")
        self.assertIn("x - y - borrow", a.computes)
        self.assertFalse(a.fits())

    def test_search(self):
        """httparse: nobody says that the bytes after the one that is found can be read. The kernel does not need them."""
        c, m, a = self.real("httparse", "scan", "parse_headers_iter")
        self.assertTrue(a.fits(), a.needs)
        compared, differ = P.rehearse(c, m, a, 40)
        self.assertGreater(compared, 20)
        self.assertEqual(differ, 0)
        self.assertEqual(P.faults_past_the_end(a, m), 0)

    def test_search_in_an_array(self):
        c = self.written["find"]
        a = P.audit(c)
        self.assertTrue(a.fits(), a.needs)
        self.assertEqual(P.rehearse(c, recognize.recognize(c), a, 40)[1], 0)

    def test_crc(self):
        # A clean checkout has no default kernel plugin. Let the build script check its input stamp.
        if os.environ.get("EVIS_USE_LIBEVIS", "1") != "0" and not os.environ.get("EVIS_PLUGIN"):
            subprocess.run(["bash", P.kernels.EVIS_BUILD], check=True, stdout=subprocess.DEVNULL)
        c, m, a = self.real("crc32fast", "crc", "update_fast_16", bytes_per_iteration=16)
        self.assertTrue(a.fits(), a.needs)
        self.assertEqual({n.status for n in a.needs} - {P.PROVED, P.FORM}, {P.GUARD})
        self.assertTrue(all(n.name.startswith("the processor") for n in a.guards()))
        compared, differ = P.rehearse(c, m, a, 40)
        self.assertGreater(compared, 20)
        self.assertEqual(differ, 0)

    def test_copy(self):
        """fdeflate: usable behind a guard. The kernel gives another result as soon as the guard is ignored."""
        c, m, a = self.real("fdeflate", "copy", "read")
        self.assertTrue(a.fits(), a.needs)
        self.assertEqual(self.status(a, "dist + len does not wrap"), {P.GUARD})
        compared, differ = P.rehearse(c, m, a, 40)
        self.assertGreater(compared, 20)
        self.assertEqual(differ, 0)
        compared, differ = P.rehearse(c, m, a, 40, obey=False)
        self.assertGreater(differ, 3)

    def test_buffers_known_to_be_apart(self):
        a = P.audit(self.written["mac"])
        self.assertEqual(self.status(a, "dst == src"), {P.LLVM}, a.needs)
        self.assertTrue(a.fits())

    def test_overlapping_buffers_are_refused(self):
        a = P.audit(self.written["mac_onto_itself"], recognize.Match("limbs", SUM))
        self.assertFalse(a.computes)
        self.assertEqual(self.status(a, "dst == src"), {P.NEVER}, a.needs)
        self.assertFalse(a.fits())
        a = P.audit(self.written["shift_by_four"])  # eight bytes at a time, four bytes apart
        self.assertEqual(self.status(a, "as if byte by byte"), {P.NEVER}, a.needs)
        self.assertFalse(a.fits())

    def test_another_stride_is_refused(self):
        c = self.written["mac_every_other"]
        self.assertIsNone(recognize.recognize(c))  # not limbs side by side, so no kernel is considered
        a = P.audit(c, recognize.Match("limbs", SUM))  # and if somebody claimed that they are
        self.assertIn("16 bytes apart", a.computes)
        self.assertFalse(a.fits())


if __name__ == "__main__":
    unittest.main(verbosity=2)

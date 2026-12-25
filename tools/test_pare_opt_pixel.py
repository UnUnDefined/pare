#!/usr/bin/env python3
"""Tests of `tools/pare_opt_pixel` and `llvm-plugin/evis/evis_vec_pixel.cpp`.

    /home/micah/work/pare-ood/pare_slot.py -- python3 -B tools/test_pare_opt_pixel.py [Class ...]

    Refit      narrow lanes for matrices from standards and for random ones, and what has to be refused
    Proofs     both solvers prove every sample kernel, and refuse wrong constants and damaged machine code
    Machine    the instructions of the kernels on this processor and in x86-model
    Contract   the colour loop of jpeg-decoder: its layer 1 contract is the formula that the plugin reads out of LLVM IR
    Plugin     synthetic.rs with kernels: right next to pages without access, over all 2^24 colours, with sources over targets.
               Changed plans, processors without AVX2, loops that are nearly right
    Decoder    jpeg-decoder and image-webp with kernels: the Val-1 workload, and all image files of the crates
"""
import ctypes
import functools
import json
import random
import re
import subprocess
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

from pare_opt_pixel import bench, codegen, planner, profit, proofs, refit  # noqa: E402
from pare_opt_pixel.refit import Form, Side, Var, clamp, floor, of  # noqa: E402

WORK = ROOT / "target/pare-x86-pixel/test"
LIMIT = 0.4  # seconds that each solver may need for the lemmas of one output


def v(g, i, kind="u8"):
    return of(Var(g, i, kind))


def total(c, *terms):
    f = Form(c)
    for x, k in terms:
        f = f.plus(x, k)
    return f


def u8(f):
    return clamp(f, 0, 255)


def i16(f):
    return clamp(f, -32768, 32767)


def kernel(sources, targets, outputs):
    return refit.canonical(sources, targets, outputs)[0]


P1, P3, P4, A1 = Side("u8", 1, (0,)), Side("u8", 3, (0, 1, 2)), Side("u8", 4, (0, 1, 2)), Side("i16", 1, (0,))


def colour(bits, rv, gu, gv, bu, cy=None, black=0):
    """Planes of y, cb, cr to RGB"""
    y, cb, cr, one = total(-black, (v(0, 0), 1)), total(-128, (v(1, 0), 1)), total(-128, (v(2, 0), 1)), 1 << bits
    row = lambda *t: u8(floor(total(one // 2, (y, one if cy is None else cy), *t), one))  # noqa: E731
    return kernel([P1] * 3, [P3], {(0, 0): row((cr, rv)), (0, 1): row((cb, gu), (cr, gv)), (0, 2): row((cb, bu))})


def fixed(x, bits):
    return round(x * (1 << bits))


def matrix(rows, bits, source=P3):
    return kernel([source], [Side("u8", len(rows), tuple(range(len(rows))))], {(0, i): u8(floor(total(1 << bits - 1, *((v(0, j), k) for j, k in enumerate(r))), 1 << bits)) for i, r in enumerate(rows)})


def vp8():
    """VP8 multiplies, drops 8 bits, adds, and drops 6 more"""
    y = floor(v(0, 0).times(19077), 256)
    part = lambda g, k: floor(v(g, 0).times(k), 256)  # noqa: E731
    return kernel([P1] * 3, [P3], {(0, 0): u8(floor(total(-14234, (y, 1), (part(2, 26149), 1)), 64)), (0, 1): u8(floor(total(8708, (y, 1), (part(1, 6419), -1), (part(2, 13320), -1)), 64)),
                                   (0, 2): u8(floor(total(-17685, (y, 1), (part(1, 33050), 1)), 64))})


def two_rows():
    """Two pixels per turn. Each mixes four neighbours of cb and of cr first, two from each of two rows"""
    near, one = Side("u8", 1, (0, 1)), 1 << 14
    mix = lambda g, i: floor(total(8, (v(g, i), 9), (v(g, 1 - i), 3), (v(g + 1, i), 3), (v(g + 1, 1 - i), 1)), 16)  # noqa: E731
    out = {}
    for i in range(2):
        y, cb, cr = total(-16, (v(0, i), 1)), total(-128, (mix(1, i), 1)), total(-128, (mix(3, i), 1))
        for j, t in enumerate([[(cr, 26149)], [(cb, -6419), (cr, -13320)], [(cb, 33050)]]):
            out[0, 3 * i + j] = u8(floor(total(one // 2, (y, 19077), *t), one))
    return kernel([Side("u8", 2, (0, 1)), near, near, near, near], [Side("u8", 6, tuple(range(6)))], out)


SAMPLES = {
    "JPEG": colour(20, 1470104, -360857, -748830, 1858077),
    "BT.601": colour(16, fixed(1.402, 16), fixed(-.344136, 16), fixed(-.714136, 16), fixed(1.772, 16)),
    "BT.709": colour(16, fixed(1.5748, 16), fixed(-.187324, 16), fixed(-.468124, 16), fixed(1.8556, 16)),
    "BT.2020": colour(14, fixed(1.4746, 14), fixed(-.164553, 14), fixed(-.571353, 14), fixed(1.8814, 14)),
    "BT.601 limited range": colour(16, 104597, -25675, -53279, 132201, 76309, 16),
    "VP8": vp8(),
    "luminance, 8 bits": kernel([P3], [P1], {(0, 0): floor(total(128, (v(0, 0), 77), (v(0, 1), 150), (v(0, 2), 29)), 256)}),
    "luminance, 16 bits": kernel([P3], [P1], {(0, 0): floor(total(1 << 15, (v(0, 0), 19595), (v(0, 1), 38470), (v(0, 2), 7471)), 1 << 16)}),
    "luminance of RGBA": kernel([P4], [P1], {(0, 0): floor(total(1 << 15, (v(0, 0), 19595), (v(0, 1), 38470), (v(0, 2), 7471)), 1 << 16)}),
    "RGB to planes": kernel([P3], [P1] * 3, {(i, 0): floor(total(c, *((v(0, j), k) for j, k in enumerate(r))), 1 << 16) for i, (c, r) in enumerate([
        (32768, (19595, 38470, 7471)), (8421375, (-11059, -21709, 32768)), (8421375, (32768, -27439, -5329))])}),
    "planes to planes": kernel([P1] * 3, [P1] * 3, {(i, 0): u8(floor(total(1 << 15, (v(0, 0), 1 << 16), *((total(-128, (v(g, 0), 1)), k) for g, k in t)), 1 << 16)) for i, t in enumerate([
        [(2, 91881)], [(1, -22554), (2, -46802)], [(1, 116130)]])}),
    "two rows of chroma": two_rows(),
    "average": kernel([P3], [P1], {(0, 0): floor(total(0, (v(0, 0), 1), (v(0, 1), 1), (v(0, 2), 1)), 3)}),
    "sepia": matrix([(402, 787, 194), (357, 702, 172), (279, 547, 134)], 10),
    "contrast": kernel([P1], [P1], {(0, 0): u8(floor(total(128 - 128 * 333, (v(0, 0), 333)), 256).plus(Form(128)))}),
    "upsample": kernel([P1, P1], [P1], {(0, 0): floor(total(2, (v(0, 0), 3), (v(1, 0), 1)), 4)}),
    "mix": kernel([A1, A1], [A1], {(0, 0): i16(total(0, (v(0, 0, "i16"), 1), (v(1, 0, "i16"), 1)))}),
    "fade": kernel([A1, A1], [A1], {(0, 0): i16(floor(total(1 << 14, (v(0, 0, "i16"), 23170), (v(1, 0, "i16"), 18000)), 1 << 15))}),
    "volume": kernel([A1], [A1], {(0, 0): floor(total(0, (v(0, 0, "i16"), 181)), 256)}),
    "gain": kernel([A1], [A1], {(0, 0): i16(floor(total(1 << 11, (v(0, 0, "i16"), 5793)), 1 << 12))}),
}


@functools.cache
def plan(name):
    return refit.refit(SAMPLES[name])


@functools.cache
def code(name):
    return codegen.generate(plan(name))


class Refit(unittest.TestCase):
    def test_samples(self):
        for name, k in SAMPLES.items():
            with self.subTest(name):
                self.assertEqual(refit.parse_kernel(str(k)), k)
                p = plan(name)  # compares lanes and formula: all inputs up to 65,536, otherwise corners and 65,536 random ones
                self.assertTrue(all(x.name for x in p.lanes))

    def test_two_inputs_exhaustively(self):
        """Floors of one input are compared on all 256 or 65,536 of them, sums of two bytes on all pairs"""
        for name in ("JPEG", "BT.601", "upsample", "gain", "contrast"):
            for F, x in plan(name).fits:
                if len(F.form.vars) <= (1 if any(a.kind == "i16" for a in F.form.vars) else 2):
                    count, every = refit.compare(Form(0, ((F, 1),)).plus(x.extra, -1), x.core)
                    self.assertTrue(every and count in (256, 65536), (name, str(F)))

    def test_no_constant_is_built_in(self):
        """Random matrices, shifts and offsets. Either the lanes are right, or there is a reason why not; most have to work."""
        rng, good, why = random.Random(3), 0, []
        for _ in range(60):
            bits = rng.randint(6, 20)
            r = lambda x: rng.randint(-int(x * (1 << bits)), int(x * (1 << bits)))  # noqa: B023,E731
            try:
                refit.refit(colour(bits, r(2), r(1), r(1), r(2), black=rng.choice([0, 16])))
                good += 1
            except refit.No as e:
                self.assertNotIn("differ", str(e))
                why.append(str(e))
        self.assertGreaterEqual(good, 50, why)

    def test_interval_solver_is_exact(self):
        """The intervals of multipliers and rounding constants: both ends compute the floor on every input, one beyond does not"""
        seen = 0
        for name in SAMPLES:
            p = plan(name)
            others = {x.core for _, x in p.fits}
            for F, x in p.fits:
                for what, lo, k, hi in (w for w in x.free if w[0] in ("multiplier", "rounding")):
                    self.assertTrue(lo <= k <= hi)
                    places = [(y, i) for y in proofs.inside(x.core, others - {x.core}) for i, c in enumerate(y.k) if c == k and (y.name.startswith("mulh") if what == "multiplier" else y.name == "dconst" or y.name == "madd" and y.a[i].name == "const")]
                    self.assertEqual(len(places), 1, (name, str(F)))
                    (y, i), = places
                    edge = {"mulhu": (0, 65535), "madd": (-32768, 32767), "dconst": (-(1 << 31), (1 << 31) - 1)}.get(y.name, (-32767, 32767))
                    for c, right in ((lo, True), (hi, True), (lo - 1, False), (hi + 1, False)):
                        if not edge[0] <= c <= edge[1]:
                            continue
                        core = proofs.changed(x.core, y, codegen.dataclasses.replace(y, k=(*y.k[:i], c, *y.k[i + 1:])))
                        self.assertEqual(proofs.really_wrong(F, codegen.dataclasses.replace(x, core=core)) is None, right, (name, str(F), what, lo, c, hi))
                        seen += 1
        self.assertGreater(seen, 20)

    def test_refused(self):
        for text, why in [("u8*1[0] u8*1[0] -> u8*1[0] ; 0.0 = 0 + 1*u8:0.0", "a source that is not used"), ("u8*1[0] -> u8*1[0] ; 0.0 = 0 + 2*u8:0.0", "bytes that do not fit"),
                          ("u8*9[0] -> u8*1[0] ; 0.0 = 0 + 1*u8:0.0", "steps that are too long"), ("u8*1[0] -> u8*2[0] ; 0.0 = 0 + 1*u8:0.0", "a target with gaps")]:
            code, left = planner.kernel(text)
            self.assertIsNone(code, why)
            self.assertTrue(left)


class Proofs(unittest.TestCase):
    def test_every_sample(self):
        """Both solvers say `unsat` to every lemma and to every step of the machine code. Wrong constants get `sat` from both."""
        for name in SAMPLES:
            with self.subTest(name):
                r = proofs.prove(plan(name), code(name))
                self.assertTrue(r["proved"], r["why"])
                for o in r["outputs"]:
                    self.assertLess(max(o["bitwuzla"], o["z3"]), LIMIT, o)
                w = proofs.refuse(plan(name), 24)
                self.assertEqual((w["missed"], w["disagree"]), ([], []))
                self.assertEqual(w["refused"], w["wrong"])
                if any(x.k for y in plan(name).lanes for x in proofs.inside(y) if x.name != "in"):
                    self.assertGreater(w["refused"], 0)

    def test_damaged_code(self):
        """A constant whose upper byte is off by one, a shuffle that swaps two channels, a store in the wrong place, no vzeroupper"""
        lines = code("JPEG").text.splitlines()
        tables = [i for i, x in enumerate(lines) if x.startswith(".byte")]
        damage = {}
        for i in tables:
            row = list(map(int, lines[i][6:].split(",")))
            row[1] = row[1] ^ 1 if row[1] != 128 else 0  # not the lower byte: some multipliers may be one more and still be right
            damage[f"constant {i}"] = [*lines[:i], ".byte " + ",".join(map(str, row)), *lines[i + 1:]]
        at = next(i for i, x in enumerate(lines) if re.match(r"vmovdqu xmmword ptr \[rcx \+ 8\]", x))
        damage["store"] = [*lines[:at], lines[at].replace("+ 8", "+ 7"), *lines[at + 1:]]
        damage["vzeroupper"] = [x for x in lines if x != "vzeroupper"]
        damage["step"] = [x.replace("add rcx, 48", "add rcx, 47") for x in lines]
        damage["count"] = [x.replace("sub r8, 16", "sub r8, 8") for x in lines]
        damage["far"] = [x.replace("[rdi + 0]", "[rdi + 1]") for x in lines]
        for what, text in damage.items():
            with self.subTest(what):
                self.assertNotEqual(text, lines)
                wrong = codegen.dataclasses.replace(code("JPEG"), text="\n".join(text) + "\n")
                try:
                    rows = proofs.ask(proofs.Walk(wrong).queries())
                except proofs.solver.Reject:
                    continue
                self.assertTrue(any((r[1], r[2]) == ("sat", "sat") for r in rows))
                self.assertFalse(any(r[1] != r[2] for r in rows))

    def test_checks_in_front(self):
        self.assertEqual(proofs.failures(proofs.ask(proofs.apart_claims())), [])


class Machine(unittest.TestCase):
    def setUp(self):
        self.codes = [code(name) for name in SAMPLES]

    def test_this_processor(self):
        r = proofs.against_cpu(self.codes, 40)
        self.assertFalse(r["mismatches"], r)

    def test_x86_model(self):
        """AnTT runs one case per instruction form in x86-model, with the results of this processor as the claim, and once more with one bit wrong"""
        self.assertEqual(proofs.uncovered(self.codes), [])
        good, refused = proofs.against_model()
        self.assertGreater(len(good), 25)
        self.assertFalse({c: why for c, why in good.items() if why})
        self.assertFalse([c for c, no in refused.items() if not no])


class Contract(unittest.TestCase):
    def test_jpeg(self):
        """Layer 1 and the plugin read the same formula out of the same loop, and the contract computes it"""
        WORK.mkdir(parents=True, exist_ok=True)
        folder = WORK / "contracts"
        bench.shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir()
        env = {"PARE_CONTRACT_OUT": str(folder), **{f"PARE_CONTRACT_{k}": x for k, x in bench.rb.MODES.items()}}
        bench.rustc(bench.sources() / "src/lib.rs", WORK / "libjpeg_decoder.rlib", "--crate-type=rlib", "--crate-name=jpeg_decoder", *bench.FEATURES["jpeg"]["plain"], f"-Zllvm-plugins={planner.plugin()}", env=env)
        survey = WORK / "survey.jsonl"
        survey.unlink(missing_ok=True)
        bench.rustc(bench.sources() / "src/lib.rs", WORK / "libjpeg_decoder.rlib", "--crate-type=rlib", "--crate-name=jpeg_decoder", *bench.FEATURES["jpeg"]["plain"], f"-Zllvm-plugins={planner.plugin()}", env={"PARE_PIXEL_SURVEY": str(survey)})
        rows = {r["function"]: r for r in planner.read(survey) if r["formula"]}
        checked = 0
        for file in folder.glob("*.jsonl"):
            for line in file.read_text().splitlines():
                c = json.loads(line)
                if c.get("kind") != "loop" or not c.get("body"):
                    continue
                r = rows.get(c["metadata"]["function"])
                if not r or "color_convert_line" not in r["function"]:
                    continue
                known = {(0, k["offset"]) if "offset" in k else None: k["value"] for k in r["known"] if "offset" in k}
                if known:
                    known[1] = 0
                try:
                    k, queries = proofs.agree(c, known)
                except refit.No:
                    continue
                if str(k) != r["formula"]:
                    continue
                self.assertEqual(proofs.failures(proofs.ask(queries)), [], r["function"])
                checked += 1
        self.assertGreaterEqual(checked, 3, "ycbcr, ycck and cmyk")
        self.assertTrue(any("ycbcr" in f for f in rows))


class Plugin(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path, cls.survey, cls.log, cls.left = bench.synthetic("pixel", "native")
        cls.plan = bench.OUT / "synthetic/native/pixel/plan.json"

    def build(self, plan, *more):
        log = WORK / "log.jsonl"
        WORK.mkdir(parents=True, exist_ok=True)
        log.unlink(missing_ok=True)
        r = subprocess.run(["rustc", "--edition=2021", "-Copt-level=3", "--cap-lints=allow", "--emit=llvm-ir", TOOLS / "pare_opt_pixel/synthetic.rs", "-o", WORK / "x.ll", f"-Zllvm-plugins={planner.plugin()}", *more],
                           env=bench.environment(PARE_PIXEL_PLAN=str(plan), PARE_PIXEL_LOG=str(log)), capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])
        return planner.read(log), r.stderr, (WORK / "x.ll").read_text()

    def test_everything_is_lowered(self):
        found = " ".join(r["function"] for r in bench.lowered(self.log))
        source = (TOOLS / "pare_opt_pixel/synthetic.rs").read_text()
        kernels = re.findall(r"^    (\w+): \[", source, re.M)
        self.assertEqual(len(kernels), 15)
        for k in [*kernels, "skipping", "planes", "flat", "rows", "sepia_in_place", "upsample_anywhere"]:
            self.assertRegex(found, rf"{len(k)}_?{k}", f"{k} was not lowered")
        self.assertFalse([w for w in self.left.values() if w != planner.PLAIN], self.left)
        self.assertFalse([r for r in self.survey if "WRONG" in r["why"]])

    def test_same_results(self):
        r = subprocess.run([self.path, "check"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:] + str(r.returncode))
        self.assertTrue(r.stdout.endswith("all good\n"))

    def test_plan_with_changes(self):
        good = json.loads(self.plan.read_text())
        log, err, text = self.build(self.plan, "-Ctarget-cpu=x86-64-v3")
        self.assertTrue(bench.lowered(log))
        self.assertIn("evis_pixel_", text)
        for change in ("formula", "asm", "proof", "min", "version", "none"):
            bad = json.loads(json.dumps(good))
            if change == "version":
                bad["version"] = 2
            elif change == "min":
                bad["kernels"][0]["min"] = 17
            elif change == "none":
                bad["kernels"][0]["proof"] = ""
            else:
                bad["kernels"][0][change] += " "
            path = WORK / "bad.json"
            path.write_text(json.dumps(bad))
            log, err, text = self.build(path, "-Ctarget-cpu=x86-64-v3")
            self.assertIn("plan refused", err, change)
            self.assertFalse(bench.lowered(log))
            self.assertNotIn("evis_pixel_", text)

    def test_processor_without_avx2(self):
        log, _, text = self.build(self.plan, "-Ctarget-cpu=x86-64")
        self.assertFalse(bench.lowered(log))
        self.assertIn("the function is not compiled for AVX2", {r["why"] for r in log})
        self.assertNotIn("evis_pixel_", text)

    def test_nearly_right(self):
        """Loops that must not get a kernel"""
        source = """#![crate_type = "rlib"]
        #[no_mangle] pub fn carry(a: &[u8], o: &mut [u8]) { let mut e = 0i32; for (o, a) in o.iter_mut().zip(a) { let x = *a as i32 * 77 + e; *o = (x >> 8).clamp(0, 255) as u8; e = x & 255; } }
        #[no_mangle] pub fn neighbour(o: &mut [u8]) { for i in 1..o.len() { o[i] = ((o[i] as u32 * 3 + o[i - 1] as u32 + 2) >> 2) as u8; } }
        #[no_mangle] pub fn stops(a: &[u8], o: &mut [u8]) { for (o, a) in o.iter_mut().zip(a) { if *a == 7 { break; } *o = ((*a as u32 * 77 + 128) >> 8) as u8; } }
        #[no_mangle] pub fn calls(a: &[u8], o: &mut [u8], f: fn()) { for (o, a) in o.iter_mut().zip(a) { f(); *o = ((*a as u32 * 77 + 128) >> 8) as u8; } }
        #[no_mangle] pub fn product(a: &[u8], b: &[u8], o: &mut [u8]) { for ((o, a), b) in o.iter_mut().zip(a).zip(b) { *o = ((*a as u32 * *b as u32 + 128) >> 8) as u8; } }
        #[no_mangle] pub fn table(a: &[u8], t: &[u8; 256], o: &mut [u8]) { for (o, a) in o.iter_mut().zip(a) { *o = t[*a as usize]; } }
        #[no_mangle] pub unsafe fn shared(a: *const u8, o: *mut u8, n: usize) { for i in 0..n { let x = *a.add(i) as u32; *o.add(i) = ((x * 77 + 128) >> 8) as u8; o.add(i).write_volatile(1); } }
        #[no_mangle] pub fn good(a: &[u8], o: &mut [u8]) { for (o, a) in o.iter_mut().zip(a) { *o = ((*a as u32 * 77 + 128) >> 8) as u8; } }
        """
        WORK.mkdir(parents=True, exist_ok=True)
        (WORK / "near.rs").write_text(source)

        def build(folder, flags, env):
            bench.rustc(WORK / "near.rs", folder / "libnear.rlib", *flags, env=env)
        survey, log, _ = bench.twice(build, WORK / "near")
        self.assertEqual({r["function"] for r in bench.lowered(log)}, {"good"})
        why = {r["function"]: r["why"] for r in survey if not r["formula"]}
        self.assertLessEqual({"carry", "stops", "calls", "product", "table", "shared"}, set(why), why)
        self.assertEqual([r["why"] for r in log if r["function"] == "neighbour"], ["the target is a few elements away from a source"])

    def test_every_sample_in_a_measured_loop(self):
        """The loops that profit.py writes get the kernels, and give the same results. What comes out faster is not a matter for a test"""
        entries = [planner.entry(str(k), code(name).text, "not looked at here") for name, k in SAMPLES.items()]
        for r in profit.measure(entries, "native"):
            self.assertIn(r["why"], (None, "LLVM's own code is as fast"), r["formula"])


class Decoder(unittest.TestCase):
    def same(self, what, count):
        out = {}
        for arm in ("plain", "pixel"):
            path, _, log, _ = bench.decoder(what, arm, "native")
            out[arm] = bench.run([path, "bench", bench.sources(what)]).stdout.split()[1], bench.run([path, "files", bench.sources(what)]).stdout
        self.assertGreater(out["plain"][1].count("\n"), count)
        self.assertEqual(out["plain"], out["pixel"])
        return out["plain"][0], " ".join(r["function"] for r in bench.lowered(log))

    def test_jpeg(self):
        got, found = self.same("jpeg", 200)
        self.assertEqual(got, bench.EXPECTED)
        self.assertIn("color_convert_line_ycbcr", found)

    def test_webp(self):
        _, found = self.same("webp", 20)
        self.assertIn("fill_row_fancy_with_2_uv_rows", found)


if __name__ == "__main__":
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    unittest.main(verbosity=2)

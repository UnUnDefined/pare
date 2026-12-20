"""Cold IR and generated Rust controls. Run directly, optionally set PARE_IR_HARVEST."""
import collections
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "target/release/pare-ir"
HARVEST = Path(os.environ.get("PARE_IR_HARVEST", ROOT.parent / "ir_harvest"))
STRIDES = (1, 2, 3, 4, 6, 8)


def synthetic():
    src = """
#![crate_type="lib"]
#[no_mangle] pub fn p32(xs:&mut [u32], mut z:u32) {
    for v in xs {z=z.wrapping_add(*v); *v=z}
}
#[no_mangle] pub fn high(xs:&[u8])->usize {
    xs.iter().position(|&b| b & 128 != 0).unwrap_or(xs.len())
}
#[no_mangle] pub fn cardinal(xs:&[u8],k:u8)->usize {
    xs.iter().filter(|&&v|v==k).count()
}
#[no_mangle] pub fn diff(x:&[u8],y:&[u8])->usize {
    x.iter().zip(y).map(|(a,b)| (a!=b) as usize).sum()
}
#[no_mangle] pub fn ascend(xs:&[u8],ys:&mut [u8],t:&[u8;256]){
    for (a,b) in xs.iter().zip(ys){*b=t[*a as usize]}
}
static TABLE:[u8;256]={let mut a=[0;256];let mut i=0;
    while i<256 {a[i]=(i*i+3) as u8;i+=1;}a};
#[no_mangle] pub fn descend(xs:&[u8],ys:&mut [u8]){
    for (a,b) in xs.iter().rev().zip(ys){*b=TABLE[*a as usize]}
}
static LIVE: std::sync::LazyLock<[u8;256]> = std::sync::LazyLock::new(||TABLE);
#[no_mangle] pub fn late(xs:&[u8],ys:&mut [u8]) {
    for (&a,b) in xs.iter().rev().zip(ys){ *b=LIVE[a as usize] }
}
#[no_mangle] pub fn fixed(xs:&[u8])->usize {
    xs.iter().position(|&v|v==3||v==32||v==69||v==121).unwrap_or(xs.len())
}
#[no_mangle] pub fn capped(xs:&[u32],z:u32,k:u32)->u32 {
    xs.iter().fold(z,|a,&v|a.saturating_sub(v).max(k))
}
#[no_mangle] pub fn wrap(xs:&[u32],z:u32,k:u32)->u32 {
    xs.iter().fold(z,|a,&v|a.wrapping_sub(v).max(k))
}
#[no_mangle] pub fn small(xs:&[i16],z:i16)->i16 {
    xs.iter().fold(z,|a,&v|a.min(v))
}
#[no_mangle] pub fn branch(xs:&[u32],z:u32,k:u32)->u32 {
    xs.iter().fold(z,|a,&v|if v<k {a^v} else {a.wrapping_add(v)})
}
#[no_mangle] pub fn mix(xs:&[u32],z:u32,k:u32)->u32 {
    xs.iter().fold(z,|a,&v|a.wrapping_mul(k).wrapping_add(v))
}
#[no_mangle] pub fn proj(xs:&[u32],z:u32)->u32 {
    xs.iter().fold(z,|a,&v|a.wrapping_add(v & !1))
}
#[no_mangle] pub fn f(x:&[f32],y:&[f32])->f32 {
    x.iter().zip(y).fold(0.,|s,(&a,&b)|s+a*b)
}
#[no_mangle] pub fn rectify(xs:&mut [f32],m:f32,k:f32) {
    for x in xs {let y=*x*m+k; *x=if y>0. {y} else {0.}}
}
#[no_mangle] pub fn fused(x:&[f32],y:&[f32])->f32 {
    x.iter().zip(y).fold(0.,|s,(&a,&b)|a.mul_add(b,s))
}
#[no_mangle] pub fn wrong_relu(xs:&mut [f32]) {
    for x in xs { *x=if *x>0. {*x} else {1.}}
}
#[no_mangle] pub fn fail(xs:&mut [i32],ys:&[i32])->Result<(),()> {
    for (a,b) in xs.iter_mut().zip(ys){*a=a.checked_mul(*b).ok_or(())?;} Ok(())
}
#[no_mangle] pub fn wrong_write(xs:&mut [u32],mut z:u32) {
    for v in xs {z=z.wrapping_add(*v); *v=z^1}
}
#[no_mangle] pub fn wrong_sum(xs:&mut [u8],mut z:u8) {
    for v in xs {z=z.saturating_add(*v); *v=z}
}
#[no_mangle] pub fn gap(xs:&[u8],k:u8)->usize {
    xs.iter().step_by(2).position(|&b| b==k).unwrap_or(xs.len())
}
#[no_mangle] pub fn not_position(xs:&[u8])->bool {xs.iter().any(|&b| b>127)}
#[no_mangle] pub fn different(xs:&[u8],k:u8)->usize {
    xs.iter().position(|&b|b!=k).unwrap_or(xs.len())
}
#[no_mangle] pub fn no_exit(xs:&mut [i32],k:i32) {
    for a in xs { *a=a.checked_mul(k).unwrap_or(0) }
}
#[no_mangle] pub fn squaring(xs:&[i8])->i32 {
    xs.iter().map(|&x|(x as i32)*(x as i32)).sum()
}
#[no_mangle] pub fn indirect(xs:&[u8],ys:&mut [u8],t:&[u8;256]){
    for (a,b) in xs.iter().zip(ys){*b=t[(*a & 15) as usize]}
}
#[no_mangle] pub fn unrelated(xs:&[u8],ys:&[u8])->usize {
    xs.iter().zip(ys).filter(|(a,b)| a==b).count()
}
#[no_mangle] pub fn shifted(xs:&[u32],z:u32)->u32 {
    xs.iter().fold(z,|a,&v|(a^v).rotate_left(7))
}
"""
    for n in STRIDES:
        src += f"""
#[no_mangle] pub fn lanes{n}(xs:&mut [u8]) {{
    let mut state=[0u8;{n}];
    for v in xs.chunks_exact_mut({n}) {{
        for i in 0..{n} {{state[i]=state[i].wrapping_add(v[i]);v[i]=state[i];}}
    }}
}}
"""
    for n in range(1, 5):
        args = ",".join(f"k{i}:u8" for i in range(n))
        expr = " || ".join(f"v==k{i}" for i in range(n))
        src += f"""
#[no_mangle] pub fn keys{n}(xs:&[u8],{args})->usize {{
    xs.iter().position(|&v|{expr}).unwrap_or(xs.len())
}}
"""
    for name, x, y in [("i", "i8", "i8"), ("u", "u8", "i8"), ("w", "i16", "i16")]:
        src += f"""
#[no_mangle] pub fn {name}(x:&[{x}],y:&[{y}])->i32 {{
    x.iter().zip(y).fold(0,|s,(&a,&b)|s.wrapping_add((a as i32)*(b as i32)))
}}
"""
    return src


def scan(path, *args):
    return json.loads(subprocess.check_output([BIN, path, "--json", *args]))


def setUpModule():
    subprocess.run(["cargo", "build", "--locked", "--release", "--bin", "pare-ir"],
                   cwd=ROOT, check=True)


class IrTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory(dir=ROOT / "target")
        cls.addClassCleanup(tmp.cleanup)
        cls.work = Path(tmp.name)
        rs = cls.work / "controls.rs"
        rs.write_text(synthetic())
        cls.irs = []
        for name, flags in [("native", ["-Ctarget-cpu=native"]),
                            ("scalar", ["-Cno-vectorize-loops", "-Cno-vectorize-slp"])]:
            ll = rs.with_name(name + ".ll")
            subprocess.run(["rustc", rs, "-O", "--emit=llvm-ir", *flags, "-o", ll], check=True)
            cls.irs.append(ll)

    def test_rust_controls(self):
        expected = {
            "p32": "scan:prefix_add_u32", "high": "bytes:find_first_non_ascii",
            "cardinal": "bytes:count_byte", "diff": "bytes:hamming_u8",
            "ascend": "lut:byte_table_map", "descend": "lut:byte_table_revmap",
            "late": "lut:byte_table_revmap", "fixed": "bytes:find_first_delim4",
            "small": "fold:general_scalar", "f": "fp:dot_f32", "fused": "fp:dot_f32", "rectify": "fp:fma_map",
            "i": "ai:dot_i8_i8", "u": "ai:dot_u8_i8", "w": "ai:dot_i16",
            "fail": "checked:overflow_map",
            **{name: "fold:general_u32" for name in ("capped", "wrap", "proj", "branch", "mix")},
            **{f"keys{i}": f"bytes:find_first_delim{i}" for i in range(1, 5)},
            **{f"lanes{i}": f"scan:prefix_add_u8_s{i}" for i in STRIDES},
        }
        for ll in self.irs:
            with self.subTest(ll=ll):
                d = scan(ll)
                self.assertEqual(d["ll_bytes"], ll.stat().st_size)
                self.assertEqual(d["total_loops"], sum(d[k] for k in
                                 ("avx2_loops", "sse2_loops", "scalar_loops")))
                fs = d["findings"]
                # Exact set equality catches all unexpected findings, including
                # positive functions also classified as a different operation.
                self.assertEqual({(f["symbol"], f["class"]) for f in fs}, set(expected.items()))
                for f in fs:
                    sym = f["symbol"]
                    if sym.startswith("lanes"):
                        self.assertEqual(f["stride"], int(sym[-1]))
                    if sym in ("capped", "wrap"):
                        op = "sat_sub" if sym == "capped" else "sub"
                        self.assertEqual(f["fold_expr"], ["max", [op, "acc", "elem"], "k"])
                    if sym == "mix":
                        self.assertEqual(f["fold_expr"], ["add", ["mul", "acc", "k"], "elem"])
                    if sym == "small":
                        self.assertEqual(f["fold_expr"], ["smin", "acc", "elem"])
                    if sym == "branch":
                        self.assertEqual(f["fold_expr"][0], "select")
                    if sym == "rectify":
                        self.assertTrue(f["details"]["relu"])
                    if sym in ("late", "descend"):
                        self.assertEqual(f["details"]["table_kind"],
                                         "guarded_static" if sym == "late" else "constant")
                    if f["llvm_vec_width"] == 256:
                        self.assertEqual(f["cost_gate"], "already_avx2")
                        self.assertEqual(f["llvm_status"], "avx2_vectorized")
                        self.assertFalse(f["actionable"])

    def test_gate_output_and_renaming(self):
        ll = self.irs[0]
        fs = scan(ll)["findings"]
        out = self.work / "filtered.json"
        subprocess.run([BIN, ll, "--only-actionable", "--out", out], check=True)
        self.assertEqual(json.loads(out.read_text())["findings"], [f for f in fs if f["actionable"]])
        if any(f["llvm_vec_width"] == 256 and f["symbol"] == "diff" for f in fs):
            self.assertFalse(any(f["actionable"] for f in fs if f["symbol"] == "diff"))
        renamed = self.work / "renamed.ll"
        renamed.write_text(ll.read_text().replace("@wrong_sum(", "@fake_prefix(")
                           .replace("@lanes6(", "@opaque(").replace("@high(", "@other("))
        by_name = {f["symbol"]: f["class"] for f in scan(renamed)["findings"]}
        self.assertNotIn("fake_prefix", by_name)
        self.assertEqual(by_name["opaque"], "scan:prefix_add_u8_s6")
        self.assertEqual(by_name["other"], "bytes:find_first_non_ascii")

    def test_movemask_control_flow(self):
        # The latch deliberately precedes the header. A stray compare, a
        # reversed predicate and a computed (rather than loaded) mask are traps.
        ll = self.work / "mask.ll"
        template = """
define i64 @NAME(ptr %a, i64 %n) {
entry:
  br label %head
latch:
  %next = add i64 %j, 16
  %end = icmp eq i64 %next, %n
  br i1 %end, label %miss, label %head
head:
  %j = phi i64 [ 0, %entry ], [ %next, %latch ]
  %p = getelementptr i8, ptr %a, i64 %j
  %x = load <16 x i8>, ptr %p
  %eq = icmp eq <16 x i8> %x, zeroinitializer
  %v = sext <16 x i1> %eq to <16 x i8>
  %m = call i32 @llvm.x86.sse2.pmovmskb.128(<16 x i8> %x)
  %hit = icmp ne i32 %m, 0
  br i1 %hit, label %found, label %latch
found:
  %k = call i32 @llvm.cttz.i32(i32 %m, i1 true)
  %idx = zext i32 %k to i64
  %answer = add i64 %j, %idx
  ret i64 %answer
miss:
  ret i64 %n
}
"""
        ll.write_text(template.replace("NAME", "a") +
                      template.replace("NAME", "b").replace("i8> %x)", "i8> %v)") +
                      template.replace("NAME", "c").replace("icmp ne i32", "icmp eq i32"))
        d = scan(ll)
        self.assertEqual((d["total_functions"], d["total_loops"], d["sse2_loops"]), (3, 3, 3))
        self.assertEqual([(f["symbol"], f["class"]) for f in d["findings"]],
                         [("a", "bytes:find_first_non_ascii")])

    def test_laws_and_cache(self):
        path = self.work / "result.json"
        args = [sys.executable, ROOT / "tools/pare_ood_discover.py", self.irs[0],
                "--out", path, "--cache", self.work / "memo.json", "--timeout-ms", "10000"]
        subprocess.run(args, check=True)
        data = json.loads(path.read_text())
        self.assertEqual(data["cache_hits"], 0)
        laws = {f["symbol"]: data["laws"][f["law_id"]]
                for f in data["reports"][0]["findings"] if "fold_expr" in f}
        self.assertEqual(laws["capped"]["absorber"], "k")
        self.assertEqual(laws["capped"]["merge"], "sat_add")
        self.assertIsNone(laws["wrap"]["merge"])
        self.assertEqual(laws["small"]["bits"], 16)
        self.assertEqual(laws["small"]["absorber"], 32768)
        self.assertEqual(laws["proj"]["pre_map"], ["and", "elem", 4294967294])
        self.assertEqual(laws["proj"]["merge"], "add")
        self.assertEqual({q["law"] for q in laws["proj"]["evidence"]["queries"]
                          if q["result"] == "unsat"},
                         {"mapped_merge", "associativity", "singleton", "extension"})
        subprocess.run(args, check=True)
        warm = json.loads(path.read_text())
        self.assertEqual(warm["cache_hits"], len(data["laws"]))
        self.assertEqual(warm["laws"], data["laws"])

    def test_project_isolation(self):
        project = self.work / "input"
        (project / "src").mkdir(parents=True)
        (project / "Cargo.toml").write_text(
            '[package]\nname="untouched"\nversion="0.1.0"\nedition="2021"\n[workspace]\n')
        (project / "src/lib.rs").write_text(
            "#[no_mangle] pub fn g(xs:&[u8])->usize {xs.iter().filter(|&&v|v==4).count()}")
        (project / "src/main.rs").write_text("fn main() {}")
        def snapshot():
            return {p: p.read_bytes() if p.is_file() else None for p in project.rglob("*")}
        before = snapshot()
        report = self.work / "project.json"
        subprocess.run(["cargo", "pare", "scan", project, "--out", report], check=True, cwd=ROOT)
        self.assertEqual(before, snapshot())
        data = json.loads(report.read_text())
        self.assertGreaterEqual(len(data["reports"]), 2)
        self.assertIn("bytes:count_byte", data["classes"])


@unittest.skipUnless(HARVEST.is_dir(), "set PARE_IR_HARVEST to the six-crate LLVM 23 harvest")
class HarvestTests(unittest.TestCase):
    # Fixture-specific oracles live only in tests. Each artifact is a fresh
    # process. Time the scan before opening the fixture for witness checks.
    def test_cold_scans(self):
        limits = {"image-png": 50, "bstr": 50, "rust-bio": 150}
        for crate in (*limits, "lz4_flex", "candle-core", "arrow-arith"):
            files = sorted((HARVEST / crate).rglob("*.ll"))
            self.assertTrue(files, crate)
            for ll in files:
                with self.subTest(file=ll.name):
                    report = scan(ll)
                    fs = report["findings"]
                    counts = collections.Counter(f["class"] for f in fs)
                    print(ll.name, report["scan_ms"], "ms", report["total_loops"], "loops",
                          len(fs), "findings", sum(f["actionable"] for f in fs), "actionable",
                          dict(sorted(counts.items())))
                    self.assertGreater(report["total_loops"], 0)
                    self.assertLess(report["scan_ms"], limits.get(crate, float("inf")))
                    self.assertEqual(report["ll_bytes"], ll.stat().st_size)
                    if crate == "image-png":
                        self.assertEqual(counts, {"bytes:find_first_delim1": 7,
                                         **{f"scan:prefix_add_u8_s{s}": 2 for s in STRIDES}})
                        for f in fs:
                            if f["class"].startswith("scan:"):
                                self.assertIn("filter::unfilter", f["demangled_hint"])
                                self.assertEqual(f["llvm_status"], "scalar")
                                self.assertTrue(f["details"]["in_place"])
                    elif crate == "bstr":
                        self.assertEqual(counts, {"bytes:find_first_non_ascii": 8})
                        self.assertEqual(sorted(f["details"]["bytes_per_iteration"] for f in fs
                                         if "first_non_ascii_byte" in f["symbol"]
                                         and f["llvm_status"] == "sse2_narrow" and f["actionable"]),
                                         [16, 64])
                    elif crate == "rust-bio":
                        self.assertEqual(counts, {"bytes:hamming_u8": 3, "bytes:count_byte": 3,
                                                  "bytes:find_first_delim1": 2})
                        for f in fs:
                            if f["class"] == "bytes:hamming_u8":
                                self.assertIn("distance::hamming", f["demangled_hint"])
                                self.assertFalse(f["actionable"])
                    elif crate == "lz4_flex":
                        self.assertFalse(fs)
                    elif crate == "candle-core":
                        self.assertEqual(counts, {"fold:general_scalar": 1877, "fold:general_u32": 4,
                                                  "fp:dot_f32": 41, "fp:fma_map": 24,
                                                  "bytes:find_first_delim1": 6})
                        self.assertTrue(any("vec_dot_f32" in f["symbol"] and f["class"] == "fp:dot_f32"
                                            and f["llvm_vec_width"] == 256 for f in fs))
                        maps = [f for f in fs if f["class"] == "fp:fma_map"]
                        self.assertEqual(sum(f["details"]["relu"] for f in maps), 21)
                        self.assertEqual(sum(f["details"]["affine"] for f in maps), 3)
                        self.assertTrue(all(not f["actionable"] for f in fs if "fold_expr" in f))
                    elif crate == "arrow-arith":
                        self.assertEqual(counts, {"checked:overflow_map": 192,
                                                  "checked:overflow_reduce": 46})
                        for f in fs:
                            early = f["class"] == "checked:overflow_map"
                            self.assertEqual(f["details"]["early_exit"], early)
                            self.assertEqual("collect_overflowing" in f["symbol"], not early)
                            self.assertEqual(f["actionable"], early)
                    self.check_witnesses(ll, fs)

    def check_witnesses(self, path, findings):
        """Independently locate every reported header, including scalar tails."""
        pending = {(f["symbol"], f["block"]): f for f in findings}
        self.assertEqual(len(pending), len(findings))
        symbols = {key[0] for key in pending}
        with path.open() as stream:
            symbol = None
            for line in stream:
                if line.startswith("define "):
                    symbol = line.partition("@")[2].partition("(")[0]
                if symbol not in symbols or not line[0].isalnum() and line[0] != "_":
                    continue
                f = pending.pop((symbol, line.partition(":")[0]), None)
                if f is None:
                    continue
                body = []
                for instruction in stream:
                    if not instruction.strip():
                        break
                    if "#dbg" not in instruction:
                        body.append(instruction)
                header = "".join(body)
                self.assertIn(" = phi ", header)
                self.assertIn("load ", header)
                self.assertIn("br i1 ", header)
                if f["llvm_vec_width"] == 256:
                    self.assertFalse(f["actionable"])
                kind = f["class"]
                if kind.startswith("scan:"):
                    self.assertIn(" = add ", header)
                    self.assertIn("store ", header)
                elif kind.startswith("fold:"):
                    op, a, b = f["fold_expr"]
                    self.assertEqual((a, b), ("acc", "elem"))
                    self.assertIn(" = mul " if op == "mul" else "@llvm." +
                                  ({"min": "umin", "max": "umax"}.get(op, op)) + ".", header)
                elif kind.startswith("checked:"):
                    self.assertIn("@llvm." + f["details"]["operation"] + ".with.overflow.", header)
                    self.assertIn("extractvalue ", header)
                elif kind == "fp:dot_f32":
                    self.assertIn(" = fmul ", header)
                    self.assertIn(" = fadd ", header)
                elif kind == "fp:fma_map":
                    self.assertIn("@llvm.maximumnum" if f["details"]["relu"] else " = fmul ", header)
                    self.assertIn("store ", header)
                elif kind.startswith("bytes:"):
                    cmp = {"bytes:hamming_u8": "ne", "bytes:find_first_non_ascii": "slt"}.get(kind, "eq")
                    self.assertIn("icmp " + cmp + " ", header)
        self.assertEqual(len(pending), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

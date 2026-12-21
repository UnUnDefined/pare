"""Cold IR and generated Rust controls. Run directly, optionally set PARE_IR_HARVEST."""
import collections
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "target/release/pare-ir"
TRAIN = ROOT.parent / "train25_harvest"
HARVEST = Path(os.environ.get("PARE_IR_HARVEST", TRAIN if TRAIN.is_dir() else ROOT.parent / "ir_harvest"))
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
    for op, expr in [("", "a"), ("and_", "a & b"), ("or_", "a | b"),
                     ("xor_", "a ^ b"), ("andnot_", "a & !b")]:
        iterator = "x.iter().zip(y).map(|(&a,&b)|" if op else "x.iter().map(|&a|"
        args = ", y:&[u64]" if op else ""
        src += f"""
#[no_mangle] pub fn bits_{op}t(x:&[u64]{args})->u64 {{
    {iterator} ({expr}).count_ones() as u64).sum()
}}
#[no_mangle] pub fn bad_{op}t(x:&[u64]{args})->u64 {{
    {iterator} (({expr}) ^ 7).count_ones() as u64).sum()
}}
"""
    for ty in ("i32", "u32", "i64", "u64"):
        for op in ("add", "sub"):
            src += f"""
#[no_mangle] pub fn safe_{op}_{ty}(x:&mut [{ty}],y:&[{ty}])->Option<()> {{
    for (v,&b) in x.iter_mut().zip(y) {{*v=v.checked_{op}(b)?}} Some(())
}}
#[no_mangle] pub fn fallback_{op}_{ty}(x:&mut [{ty}],k:{ty}) {{
    for v in x {{*v=v.checked_{op}(k).unwrap_or(9)}}
}}
"""
    for bits in (8, 16, 32, 64):
        src += f"""
#[no_mangle] pub fn mapped{bits}(x:&[u{bits}],s:u{bits})->u{bits} {{
    x.iter().fold(s, |a,&v| a.wrapping_add(v.wrapping_mul(v)))
}}
"""
    src += """
#[no_mangle] pub fn cardinal32(x:&[u64])->u32 { x.iter().map(|v|v.count_ones()).sum() }
#[no_mangle] pub fn stray(x:&[u64])->u64 { x.iter().map(|v|(v+1).count_ones() as u64).sum() }
#[no_mangle] pub fn masked(x:&[u64])->u64 { x.iter().map(|v|(v & 42).count_ones() as u64).sum() }
#[no_mangle] pub fn bits_gap(x:&[u64])->u64 {x.iter().step_by(2).map(|v|v.count_ones() as u64).sum()}
#[no_mangle] pub fn other_pop(x:&[u64])->u64 { x.iter().fold(0,|a,v|a^(v.count_ones() as u64)) }
#[no_mangle] pub fn dot64(x:&[f64],y:&[f64])->f64 {
    x.iter().zip(y).fold(0.,|s,(&a,&b)|s+a*b)
}
#[no_mangle] pub fn dotf64(x:&[f64],y:&[f64])->f64 {
    x.iter().zip(y).fold(0.,|s,(&a,&b)|a.mul_add(b,s))
}
#[no_mangle] pub fn sax64(x:&[f64],y:&mut [f64],m:f64) {
    for (&a,b) in x.iter().zip(y){*b=a.mul_add(m,*b)}
}
#[no_mangle] pub fn affine64(x:&mut [f64],m:f64,k:f64) {
    for a in x {*a=*a*m+k}
}
#[no_mangle] pub fn relu64(x:&mut [f64],m:f64,k:f64) {
    for a in x {let b=a.mul_add(m,k);*a=if b>0. {b} else {0.}}
}
#[no_mangle] pub fn wrong64(x:&mut [f64],m:f64,k:f64) {
    for a in x {let b=a.mul_add(m,k);*a=if b>0. {b} else {1.}}
}
#[no_mangle] pub fn nodot64(x:&[f64])->f64 {x.iter().map(|v|v*v).sum()}
#[no_mangle] pub fn noaffine64(x:&mut [f64],k:f64) {for a in x {*a=*a * *a+k}}
#[no_mangle] pub fn nosax64(x:&[f64],y:&mut [f64]) {for (&a,b) in x.iter().zip(y){*b=a.mul_add(*b,*b)}}
#[no_mangle] pub fn both(x:&[u32])->(u32,u32) {
    x.iter().fold((u32::MAX,0),|(l,h),&v|(l.min(v),h.max(v)))
}
#[no_mangle] pub fn signed_pair(x:&[i16])->(i16,i16) {
    x.iter().fold((i16::MAX,i16::MIN),|(l,h),&v|(l.min(v),h.max(v)))
}
#[no_mangle] pub fn wrong_extrema(x:&[u32])->(u32,u32) {
    x.iter().fold((u32::MAX,0),|(l,h),&v|(l.min(v),h.max(v ^ 1)))
}
#[no_mangle] pub fn wrong_moments(x:&[u32])->(u32,u32) {
    x.iter().fold((0,0),|(l,h),&v|(l.wrapping_add(v),h.wrapping_add(v.wrapping_pow(3))))
}
#[no_mangle] pub fn moments(x:&[u32])->(u32,u32) {
    x.iter().fold((0,0),|(l,h),&v|(l.wrapping_add(v),h.wrapping_add(v.wrapping_mul(v))))
}
#[no_mangle] pub fn adler(x:&[u8])->(u32,u32) {
    x.iter().fold((1,0),|(l,h),&v|{let a=(l+v as u32)%65521;(a,(h+a)%65521)})
}
#[no_mangle] pub fn wrong_adler(x:&[u8])->(u32,u32) {
    x.iter().fold((1,0),|(l,h),&v|{let a=(l+v as u32)%65519;(a,(h+a)%65519)})
}
#[inline(never)] fn helper(x:&[u8], k:u8)->usize {x.iter().position(|&b| b==k).unwrap_or(x.len())}
#[no_mangle] pub fn invoke_helper(x:&[u8], k:u8)->usize {helper(x,k)+1}
"""
    return src


def hardcoded_names():
    """Audit recognizers, metadata and the path between input and recognition."""
    src = ROOT / "src/bin"
    paths = [src / "pare-ir.rs", *sorted((src / "pare-ir").glob("*.rs"))]
    manifest = json.loads((ROOT / "benchmarks/ood_real_projects/SPLIT_MANIFEST.json").read_text())
    names = {n.replace("-", "_").lower() for row in manifest["splits"]["train"]
             for n in (row["id"], row.get("crate", row["id"]))}
    findings = []
    for path in paths:
        for i, line in enumerate(path.read_text().splitlines(), 1):
            tokens = set(re.findall(r"\b[\w-]+\b", line.lower().replace("-", "_")))
            if (tokens & names or re.search(r"@(?!llvm\.)[A-Za-z_]", line)
                    or re.search(r'\b(?:symbol|hint|decl|demangled_hint)\s*(?:[!=]=|\.'
                                 r'(?:contains|starts_with|ends_with|find|matches))', line)
                    or re.search(r'"(?:_R|_ZN|[A-Za-z_]+::)[\w:]+', line)):
                findings.append((path.name, i, line.strip()))
    return findings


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
            **{f"safe_{op}_{ty}": f"checked:{op}_{ty}" for op in ("add", "sub")
               for ty in ("i32", "u32", "i64", "u64")},
            **{f"bits_{op}t": f"bitset:{op}popcnt_u64"
               for op in ("", "and_", "or_", "xor_", "andnot_")},
            "cardinal32": "bitset:popcnt_u64", "dot64": "fp:dot_f64", "dotf64": "fp:dot_f64",
            "sax64": "fp:fma_saxpy_f64", "relu64": "fp:fma_relu_f64",
            "affine64": "fp:fma_affine_f64", "helper": "bytes:find_first_delim1",
            "signed_pair": "fold:signed_min_max",
            "both": "fold:min_max", "moments": "fold:sum_sq", "adler": "fold:adler32",
            "mapped32": "fold:general_u32",
            **{f"mapped{n}": "fold:general_scalar" for n in (8, 16, 64)},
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
                names = {("helper" if f["symbol"].endswith("6helper") else f["symbol"], f["class"])
                         for f in fs}
                self.assertEqual(names, set(expected.items()))
                for f in fs:
                    spec = f["rewrite_spec"]
                    if not f["actionable"]:
                        self.assertIsNone(spec)
                        continue
                    self.assertEqual(spec["header_bb"], f["block"])
                    self.assertEqual(spec["cert_key"], f["recommended_cert"])
                    self.assertTrue({"preheader_bb", "exit_bb", "ssa_args", "result_phi",
                                     "noalias_safe", "can_rewrite_loop"} <= spec.keys())
                    if f["symbol"].startswith("safe_"):
                        self.assertFalse(spec["can_rewrite_loop"])
                    if f["symbol"].endswith("6helper"):
                        self.assertIn("define internal fastcc", ll.read_text())
                        self.assertTrue(spec["can_rewrite_loop"])
                        self.assertEqual(spec["ssa_args"], [{"name": "%x.0", "ty": "ptr"},
                                         {"name": "%x.1", "ty": "i64"}, {"name": "%0", "ty": "i8"}])
                        phi = spec["result_phi"]
                        self.assertIn(phi["name"] + " = phi i64 ", ll.read_text())
                        self.assertIn(f'[ {phi["incoming"]}, %{phi["incoming_bb"]} ]', ll.read_text())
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

    def test_no_name_pins(self):
        self.assertEqual(hardcoded_names(), [])
        ll = self.irs[1]
        original = ll.read_text()
        symbols = re.findall(r"^define .*?@([^(]+)\(", original, flags=re.M)
        mapping = {s: f"r{n}" for n, s in enumerate(symbols)}
        renamed = self.work / "anonymous.ll"
        renamed.write_text(re.sub(r"@([\w.$-]+)\(", lambda m: "@" + mapping.get(m[1], m[1]) + "(",
                                  re.sub(r"^;.*$", "", original, flags=re.M)))
        self.assertEqual([(mapping[f["symbol"]], f["class"], f["block"], f["rewrite_spec"])
                          for f in scan(ll)["findings"]],
                         [(f["symbol"], f["class"], f["block"], f["rewrite_spec"])
                          for f in scan(renamed)["findings"]])

    def test_word_scan_seeds(self):
        ll = self.work / "word_scan.ll"

        def loop(name, seed, n, start=0, unroll=8, before="", result="void"):
            prev = "%acc"
            steps = []
            for k in range(unroll):
                steps.append(f"""  %ptr{k} = getelementptr i8, ptr %base, i64 {4*k}
  %v{k} = load i32, ptr %ptr{k}
  %r{k} = add i32 %v{k}, {prev}
  store i32 %r{k}, ptr %ptr{k}""")
                prev = f"%r{k}"
            ty = "void" if result == "void" else "i32"
            body = "\n".join(steps)
            return f"""
define {ty} @{name}(ptr %dst, i32 %seed, i64 %len) {{
entry:
  {before}
  br label %head
head:
  %i = phi i64 [ {start}, %entry ], [ %j, %head ]
  %acc = phi i32 [ {seed}, %entry ], [ {prev}, %head ]
  %base = getelementptr [4 x i8], ptr %dst, i64 %i
{body}
  %j = add nuw i64 %i, {unroll}
  %end = icmp eq i64 %j, {n}
  br i1 %end, label %exit, label %head
exit:
  ret {result}
}}
"""

        first = "%first = load i32, ptr %dst"
        constant = loop("fixed", "1", 128, result="i32 %r7")
        result_phi = loop("joined", "%seed", 256, result="i32 %r7").replace(
            "ret i32 %r7", "%last = phi i32 [ %r7, %head ]\n  ret i32 %last")
        ll.write_text(constant + result_phi + loop("word", "%seed", "%len", unroll=1)
                      + loop("negative", "-1", 65536)
                      + loop("incomplete", "1", 257)
                      + loop("zero", "0", 256)
                      + loop("prior", "%first", 257, start=1, before=first)
                      + loop("twice", "%first", 128, before=first)
                      + loop("stale", "%first", 257, start=1,
                             before=first + "\n  store i32 2, ptr %dst")
                      + constant.replace("@fixed", "@escaped").replace("ret i32 %r7", "ret i32 %r6")
                      + constant.replace("@fixed", "@wrong").replace("%v4, %r3", "%v4, %r2")
                      + constant.replace("@fixed", "@nowrap").replace("add i32", "add nsw i32"))
        fs = {f["symbol"]: f for f in scan(ll)["findings"]}
        seeded = {"fixed": "1", "word": "%seed", "joined": "%seed",
                  "negative": "-1", "twice": "%first", "escaped": "1", "incomplete": "1"}
        self.assertEqual(set(fs), seeded.keys() | {"zero", "prior", "stale"})
        for name, f in fs.items():
            spec = f["rewrite_spec"]
            self.assertEqual(spec["cert_ready"], name not in ("stale", "escaped", "incomplete"), name)
            self.assertEqual(f["details"]["unroll"], 1 if name == "word" else 8)
            key = "scan:prefix_sum_u32" + ("_seeded" if name in seeded else "")
            self.assertEqual(f["recommended_cert"], key)
            self.assertEqual(spec["cert_key"], key)
            args = spec["ssa_args"]
            self.assertEqual(args[0], {"name": "%dst", "ty": "ptr"})
            self.assertEqual(args[1]["ty"], "i64")
            if name in seeded:
                self.assertEqual(args[2], {"name": seeded[name], "ty": "i32"})
            else:
                self.assertEqual(len(args), 2)
        self.assertEqual(fs["prior"]["rewrite_spec"]["ssa_args"][1]["name"], "257")
        self.assertEqual(fs["fixed"]["rewrite_spec"]["live_outs"], [{"name": "%r7", "ty": "i32"}])
        self.assertEqual(fs["joined"]["rewrite_spec"]["result_phi"]["incoming"], "%r7")

    def test_memory_word_carry(self):
        ll = self.work / "previous.ll"
        template = """
define void @prior(ptr %dst) {
entry:
  br label %head
head:
  %i = phi i64 [ 1, %entry ], [ %next, %head ]
  %p = getelementptr i32, ptr %dst, i64 %i
  %q = getelementptr i32, ptr %p, i64 -1
  %last = load i32, ptr %q
  %word = load i32, ptr %p
  %sum = add i32 %last, %word
  store i32 %sum, ptr %p
  %next = add i64 %i, 1
  %end = icmp eq i64 %next, 257
  br i1 %end, label %done, label %head
done:
  ret void
}
"""
        ll.write_text(template + template.replace("@prior", "@offset").replace("i64 -1", "i64 -2"))
        hit, = scan(ll)["findings"]
        self.assertEqual(hit["recommended_cert"], "scan:prefix_sum_u32")
        self.assertTrue(hit["details"]["memory_carry"])
        self.assertTrue(hit["rewrite_spec"]["cert_ready"])
        self.assertEqual([a["name"] for a in hit["rewrite_spec"]["ssa_args"]], ["%dst", "257"])

    def test_chained_delimiters(self):
        ll = self.work / "branches.ll"

        def chain(name, count):
            checks = []
            for k in range(count):
                nxt = "step" if k + 1 == count else f"test{k+1}"
                checks.append(f"""test{k}:
  %c{k} = icmp eq i8 %x, {k+1}
  br i1 %c{k}, label %hit, label %{nxt}""")
            body = "\n".join(checks).replace("test0:", """test0:
  %p = getelementptr i8, ptr %buf, i64 %i
  %x = load i8, ptr %p""")
            return f"""
define i64 @{name}(ptr %buf, i64 %len) {{
entry:
  br label %head
head:
  %i = phi i64 [ 0, %entry ], [ %j, %step ]
  %more = icmp ult i64 %i, %len
  br i1 %more, label %test0, label %miss
{body}
step:
  %j = add i64 %i, 1
  br label %head
hit:
  ret i64 %i
miss:
  ret i64 %len
}}
"""

        shared = chain("shared", 2).replace("label %hit", "label %miss").replace(
            "hit:\n  ret i64 %i\nmiss:\n  ret i64 %len",
            "miss:\n  %r = phi i64 [ %i, %test0 ], [ %i, %test1 ], [ %len, %head ]\n  ret i64 %r")
        ll.write_text("".join(chain(f"k{n}", n) for n in range(1, 6)) + shared
                      + chain("mixed", 3).replace("icmp eq i8 %x, 2", "icmp ult i8 %x, 2")
                      + chain("reverse", 3).replace("icmp eq i8 %x, 1", "icmp ne i8 %x, 1")
                      + chain("other", 2).replace("label %hit, label %step", "label %miss, label %step")
                      + chain("stride", 2).replace("add i64 %i, 1", "add i64 %i, 2"))
        fs = {f["symbol"]: f for f in scan(ll)["findings"]}
        self.assert_byte_class(fs.pop("mixed"), lambda b: b < 2 or b == 3)
        self.assert_byte_class(fs.pop("k5"), lambda b: 1 <= b <= 5)
        self.assertEqual(set(fs), {"k1", "k2", "k3", "k4", "shared"})
        for name, f in fs.items():
            k = 2 if name == "shared" else int(name[-1])
            self.assertEqual(f["recommended_cert"], f"bytes:find_first_delim{k}")
            spec = f["rewrite_spec"]
            self.assertEqual(len(spec["body_bbs"]), k+2)
            self.assertEqual([a["name"] for a in spec["ssa_args"][2:]],
                             [str(i+1) for i in range(k)])
            self.assertTrue(spec["can_rewrite_loop"], name)
            self.assertEqual(spec["cert_ready"], spec["cert_available"])

    def assert_byte_class(self, finding, expected, size=32):
        key = "bytes:find_first_nibble_lut" if size == 32 else "bytes:find_first_byte_class"
        self.assertEqual(finding["recommended_cert"], key)
        self.assertTrue(finding["details"]["early_exit"])
        spec = finding["rewrite_spec"]
        self.assertTrue(spec["cert_available"])
        self.assertFalse(spec["cert_ready"])
        self.assertFalse(spec["can_rewrite_loop"])
        lut = bytes.fromhex(finding["details"]["lut_hex"])
        self.assertEqual(len(lut), size)
        for b in range(256):
            hit = any(lut[k + (b & 15)] & lut[k + 16 + (b >> 4)]
                      for k in range(0, size, 32))
            self.assertEqual(hit, expected(b), (finding["symbol"], b))

    def test_rust_byte_classes(self):
        src = """
#![crate_type="lib"]
static TABLE:[u8;256]={let mut a=[0;256];let mut i=0;
    while i<256 {a[i]=(i%7==0) as u8;i+=1;}a};
#[no_mangle] pub fn tab(xs:&[u8])->usize {
    xs.iter().position(|&b|TABLE[b as usize]!=0).unwrap_or(xs.len())
}
static HALF:[u8;128]={let mut a=[0;128];let mut i=0;
    while i<128 {a[i]=(i%5==3) as u8;i+=1;}a};
#[no_mangle] pub fn half(xs:&[u8])->usize {
    xs.iter().position(|&b|b<128 && HALF[b as usize]!=0).unwrap_or(xs.len())
}
#[no_mangle] pub fn xml(xs:&[u8])->usize {
    xs.iter().position(|&b| b<32 || b==b'<' || b==b'&' || b==127).unwrap_or(xs.len())
}
#[no_mangle] pub fn http(xs:&[u8])->usize {
    xs.iter().position(|&b| !(b.is_ascii_alphanumeric() || b == b'-' || b == b'_')).unwrap_or(xs.len())
}
#[no_mangle] pub fn many(xs:&[u8])->usize {
    xs.iter().position(|&b|matches!(b,3|17|25|32|34|66|89|201|247)).unwrap_or(xs.len())
}
#[no_mangle] pub fn shift(xs:&[u8])->usize {
    xs.iter().position(|&b| b<64 && (0x3838301a911271u64 >> b)&1 != 0).unwrap_or(xs.len())
}
#[no_mangle] pub fn ascii(xs:&[u8])->usize {
    xs.iter().position(|&b| b.is_ascii_whitespace()).unwrap_or(xs.len())
}
#[no_mangle] pub fn signed(xs:&[u8])->usize {
    xs.iter().position(|&b| (b as i8) < -32).unwrap_or(xs.len())
}
"""
        expected = {
            "xml": lambda b: b < 32 or b in b"<&" or b == 127,
            "http": lambda b: not (bytes([b]).isalnum() or b in b"-_"),
            "many": lambda b: b in (3, 17, 25, 32, 34, 66, 89, 201, 247),
            "tab": lambda b: b % 7 == 0,
            "half": lambda b: b < 128 and b % 5 == 3,
            "shift": lambda b: bool((0x3838301a911271 >> b) & 1),
            "ascii": lambda b: b in (9, 10, 12, 13, 32),
            "signed": lambda b: 128 <= b < 224,
        }
        ll = self.work / "classes.ll"
        subprocess.run(["rustc", "-O", "--emit=llvm-ir", "-o", ll, "-"],
                       input=src, check=True, text=True)
        text = ll.read_text()
        self.assertIn("constant [256 x i8]", text)
        self.assertIn("constant [128 x i8]", text)
        self.assertIn("switch i8 ", text)
        fs = scan(ll)["findings"]
        self.assertCountEqual([f["symbol"] for f in fs], expected)
        for f in fs:
            self.assert_byte_class(f, expected[f["symbol"]])
            self.assertEqual(f["details"]["constant_lookup"], f["symbol"] in ("tab", "half"))

    def test_class_tables_and_guards(self):
        ll = self.work / "tables.ll"
        template = """
define i64 @NAME(ptr %base, i64 %len) {
entry:
  br label %head
head:
  %i = phi i64 [ 0, %entry ], [ %next, %step ]
  %p = getelementptr i8, ptr %base, i64 %i
  %b = load i8, ptr %p
  %safe = icmp ult i8 %b, 128
  br i1 %safe, label %read, label %step
read:
  %idx = zext i8 %b to i64
  %q = getelementptr [SIZE x i8], ptr @TABLE, i64 0, i64 %idx
  %t = load i8, ptr %q
  %hit = icmp ne i8 %t, 0
  br i1 %hit, label %found, label %step
step:
  %next = add i64 %i, 1
  %done = icmp eq i64 %next, %len
  br i1 %done, label %miss, label %head
found:
  ret i64 %i
miss:
  ret i64 %len
}
"""
        short = template.replace("SIZE", "128").replace("TABLE", "small")
        unguarded = template.replace("br i1 %safe, label %read, label %step", "br label %read")
        full = unguarded.replace("SIZE", "256").replace("TABLE", "diag")
        entries = ", ".join(f"i8 {b % 3}" for b in range(128))
        diag = "".join(r"\FF" if b // 16 == b % 16 else r"\00" for b in range(256))
        # Fifteen distinct nonempty rows, but just four nonempty columns.
        def column(b):
            return bool((b >> 4) & (1 << (b & 15)))

        cols = "".join(r"\01" if column(b) else r"\00" for b in range(256))
        ll.write_text(f'@small = constant [128 x i8] [{entries}]\n'
                      f'@cols = constant [256 x i8] c"{cols}"\n'
                      f'@diag = constant [256 x i8] c"{diag}"\n'
                      f'@mutable = global [256 x i8] c"{diag}"\n'
                      + short.replace("NAME", "guarded")
                      + full.replace("NAME", "wide")
                      + full.replace("NAME", "columns").replace("@diag", "@cols")
                      + full.replace("NAME", "mutable_table").replace("@diag", "@mutable")
                      + full.replace("NAME", "oob").replace("@diag", "@small").replace("256", "128")
                      + full.replace("NAME", "volatile_load").replace("load i8", "load volatile i8")
                      + full.replace("NAME", "stride").replace("add i64 %i, 1", "add i64 %i, 2")
                      + full.replace("NAME", "state").replace("zext i8 %b to i64", "add i64 %i, 1"))
        fs = {f["symbol"]: f for f in scan(ll)["findings"]}
        self.assertEqual(set(fs), {"guarded", "wide", "columns"})
        self.assert_byte_class(fs["columns"], column)
        self.assert_byte_class(fs["guarded"], lambda b: b < 128 and b % 3 != 0)
        self.assert_byte_class(fs["wide"], lambda b: b // 16 == b % 16, 64)

    def test_narrow_byte_class(self):
        ll = self.work / "lanes.ll"
        template = """
define i64 @NAME(ptr %base, i64 %n) {
entry:
  br label %head
head:
  %i = phi i64 [ 0, %entry ], [ %next, %step ]
  %p = getelementptr i8, ptr %base, i64 %i
  %b = load <16 x i8>, ptr %p
  %lo = icmp ule <16 x i8> %b, splat (i8 31)
  %hi = icmp sge <16 x i8> %b, splat (i8 97)
  %stop = xor <16 x i1> %lo, %hi
  %bits = bitcast <16 x i1> %stop to i16
  %hit = icmp ne i16 %bits, 0
  br i1 %hit, label %found, label %step
step:
  %next = add i64 %i, 16
  %done = icmp eq i64 %next, %n
  br i1 %done, label %miss, label %head
found:
  %k = call i16 @llvm.cttz.i16(i16 %bits, i1 true)
  %z = zext i16 %k to i64
  %pos = add i64 %i, %z
  ret i64 %pos
miss:
  ret i64 %n
}
"""
        ll.write_text(template.replace("NAME", "ok") +
                      template.replace("NAME", "reversed").replace("icmp ne i16", "icmp eq i16") +
                      template.replace("NAME", "gap").replace("add i64 %i, 16", "add i64 %i, 32"))
        f, = scan(ll)["findings"]
        self.assertEqual((f["symbol"], f["llvm_vec_width"]), ("ok", 128))
        self.assert_byte_class(f, lambda b: b <= 31 or 97 <= b < 128)

    def test_byte_vector_gate(self):
        ll = self.work / "byte_vectors.ll"
        hamming = """
define void @distN(ptr %a, ptr %b, i64 %len) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %j, %loop ]
  %d = phi <N x i32> [ zeroinitializer, %entry ], [ %sum, %loop ]
  %p = getelementptr i8, ptr %a, i64 %i
  %q = getelementptr i8, ptr %b, i64 %i
  %x = load <N x i8>, ptr %p
  %y = load <N x i8>, ptr %q
  %mask = icmp ne <N x i8> %x, %y
  %inc = zext <N x i1> %mask to <N x i32>
  %sum = add <N x i32> %d, %inc
  %j = add i64 %i, N
  %done = icmp eq i64 %j, %len
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
"""
        packed = (hamming.replace("@dist", "@packed").replace("<N x i32>", "i64")
                  .replace("zeroinitializer", "0")
                  .replace("%inc = zext <N x i1> %mask to i64",
                           "%bits = bitcast <N x i1> %mask to iN\n"
                           "  %pop = call iN @llvm.ctpop.iN(iN %bits)\n"
                           "  %inc = zext iN %pop to i64"))
        ascii_loop = """
define i64 @highN(ptr %a, i64 %len) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %j, %step ]
  %p = getelementptr i8, ptr %a, i64 %i
  %x = load <N x i8>, ptr %p
  %mask = icmp slt <N x i8> %x, zeroinitializer
  %bits = bitcast <N x i1> %mask to iN
  %ok = icmp eq iN %bits, 0
  br i1 %ok, label %step, label %hit
step:
  %j = add i64 %i, N
  %done = icmp eq i64 %j, %len
  br i1 %done, label %exit, label %loop
hit:
  %k = call iN @llvm.cttz.iN(iN %bits, i1 true)
  %pos = zext iN %k to i64
  %index = add i64 %i, %pos
  ret i64 %index
exit:
  ret i64 %len
}
"""
        ll.write_text("".join((hamming + packed + ascii_loop).replace("N", str(n))
                              for n in (16, 32)))
        fs = scan(ll)["findings"]
        self.assertEqual(len(fs), 6)
        for f in fs:
            narrow = f["symbol"].endswith("16")
            self.assertEqual(f["llvm_vec_width"], 128 if narrow else 256)
            self.assertEqual(f["actionable"], narrow)
            self.assertEqual(f["recommended_cert"], "bytes:find_first_non_ascii"
                             if f["symbol"].startswith("high") else "bytes:hamming_u8")
            if narrow:
                self.assertFalse(f["rewrite_spec"]["can_rewrite_loop"])
        self.assertEqual(scan(ll, "--only-actionable")["findings"], [f for f in fs if f["actionable"]])

    def test_checked_intrinsic_binding(self):
        ll = self.work / "overflow.ll"
        template = """
define void @NAME(ptr %dst, i64 %len, i32 %k) {
start:
  br label %loop
loop:
  %i = phi i64 [ 0, %start ], [ %next, %write ]
  %p = getelementptr i32, ptr %dst, i64 %i
  %v = load i32, ptr %p
  %pair = call { i32, i1 } @llvm.OP.with.overflow.i32(i32 %v, i32 %k)
  %err = extractvalue { i32, i1 } %pair, 1
  %sum = extractvalue { i32, i1 } %pair, 0
  br i1 %err, label %done, label %write
write:
  store i32 %sum, ptr %p
  %next = add i64 %i, 1
  %end = icmp eq i64 %next, %len
  br i1 %end, label %done, label %loop
done:
  ret void
}
"""
        ops = {"uadd": "add_u32", "sadd": "add_i32", "usub": "sub_u32", "ssub": "sub_i32"}
        exact = "".join(template.replace("NAME", op).replace("OP", op) for op in ops)
        ll.write_text(exact + exact.replace("void @", "void @bad_")
                      .replace("%err, label %done, label %write", "%err, label %write, label %done")
                      + exact.replace("void @", "void @wrong_").replace("overflow.i32", "overflow.i64"))
        findings = scan(ll)["findings"]
        self.assertEqual({f["symbol"]: f["class"] for f in findings},
                         {op: "checked:" + kind for op, kind in ops.items()})
        for f in findings:
            self.assertEqual(f["rewrite_spec"]["ssa_args"][-1], {"name": "%k", "ty": "i32"})
            self.assertFalse(f["rewrite_spec"]["can_rewrite_loop"])

    def test_split_searches(self):
        ll = self.work / "search.ll"
        index = """
define i64 @NAME(ptr %base, i64 %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %step ]
  %more = icmp ult i64 %i, %n
  br i1 %more, label %read, label %miss
read:
  %p = getelementptr i8, ptr %base, i64 %i
  %byte = load i8, ptr %p
  %hit = icmp eq i8 %byte, 7
  br i1 %hit, label %found, label %step
step:
  %next = add i64 %i, 1
  br label %loop
found:
  ret i64 %i
miss:
  ret i64 %n
}
"""
        ptr = """
define ptr @raw(ptr %base, ptr %end) {
entry:
  br label %loop
loop:
  %p = phi ptr [ %base, %entry ], [ %next, %step ]
  %byte = load i8, ptr %p
  %hit = icmp slt i8 %byte, 0
  br i1 %hit, label %found, label %step
step:
  %next = getelementptr i8, ptr %p, i64 1
  %more = icmp ne ptr %next, %end
  br i1 %more, label %loop, label %miss
found:
  ret ptr %p
miss:
  ret ptr %end
}
"""
        dual = (ptr.replace("ptr @raw(ptr %base, ptr %end)", "i64 @dual(ptr %base, i64 %n)")
                .replace("entry:\n", "entry:\n  %end = getelementptr i8, ptr %base, i64 %n\n")
                .replace("loop:\n", "loop:\n  %i = phi i64 [ 0, %entry ], [ %j, %step ]\n")
                .replace("step:\n", "step:\n  %j = add i64 %i, 1\n")
                .replace("ret ptr %p", "%r = phi i64 [ %i, %loop ]\n  ret i64 %r")
                .replace("ret ptr %end", "ret i64 %n"))
        cases = []
        for k in range(2, 5):
            arms = "".join(f"    i8 {j}, label %found\n" for j in range(k))
            cases.append(dual.replace("@dual", f"@switch{k}").replace(
                "  %hit = icmp slt i8 %byte, 0\n  br i1 %hit, label %found, label %step",
                f"  switch i8 %byte, label %step [\n{arms}  ]"))
        inline = cases[2].replace("@switch4", "@inline4").replace("[\n    i8 ", "[ i8 ").replace(
            "\n    i8 ", " i8 ").replace("\n  ]", " ]")
        ll.write_text(ptr + dual + inline + "".join(cases) + index.replace("NAME", "index")
                      + index.replace("NAME", "escape").replace("ret i64 %i",
                        "%v = zext i8 %byte to i64\n  %r = add i64 %v, %i\n  ret i64 %r")
                      + index.replace("NAME", "reverse").replace("icmp ult", "icmp ugt"))
        specs = {f["symbol"]: f["rewrite_spec"] for f in scan(ll)["findings"]}
        self.assertEqual(set(specs), {"raw", "index", "dual", "switch2", "switch3",
                                     "switch4", "inline4", "escape", "reverse"})
        for name, spec in specs.items():
            self.assertEqual(spec["can_rewrite_loop"], name not in ("escape", "reverse"), name)
            if not spec["can_rewrite_loop"]:
                continue
            self.assertEqual(spec["exit_mode"], "split_ult_len")
            self.assertEqual((spec["early_exit_bb"], spec["exit_bb"]), ("found", "miss"))
            self.assertEqual(set(spec["body_bbs"]), {"loop", "step", "read"} if name == "index"
                             else {"loop", "step"})
            self.assertEqual(spec["cert_ready"], spec["cert_available"])
            if name.startswith(("switch", "inline")):
                self.assertEqual(spec["cert_key"], "bytes:find_first_delim" + name[-1])
                self.assertEqual(len(spec["ssa_args"]), 2 + int(name[-1]))
        self.assertEqual(specs["raw"]["ssa_args"][1],
                         {"op": "ptrdiff", "base": "%base", "end": "%end", "ty": "i64"})
        self.assertEqual(specs["dual"]["ssa_args"][1]["name"], "%n")
        self.assertEqual(specs["dual"]["result_phi"]["incoming"], "%i")
        self.assertEqual(specs["index"]["live_outs"], [{"name": "%i", "ty": "i64"}])

    def test_checked_two_exits_and_unrolling(self):
        def kernel(op, ty, u):
            t = "i" + ty[1:]
            pair = f"{{ {t}, i1 }}"
            intrinsic = ("s" if ty.startswith("i") else "u") + op
            name = f"{op}_{ty}_{u}"
            text = f"""
define i64 @{name}(ptr noalias %a, ptr noalias %b, ptr noalias %out, i64 %n) {{
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %write{u-1} ]
"""
            errors = []
            for j in range(u):
                idx = "%i" if j == 0 else f"%i{j}"
                pred = "%loop" if j == 0 else f"%write{j-1}"
                errors.append(f"[ {idx}, {pred} ]")
                if j:
                    text += f"  {idx} = or disjoint i64 %i, {j}\n"
                text += f"""  %ap{j} = getelementptr {t}, ptr %a, i64 {idx}
  %bp{j} = getelementptr {t}, ptr %b, i64 {idx}
  %x{j} = load {t}, ptr %ap{j}
  %y{j} = load {t}, ptr %bp{j}
  %pair{j} = call {pair} @llvm.{intrinsic}.with.overflow.{t}({t} %x{j}, {t} %y{j})
  %flag{j} = extractvalue {pair} %pair{j}, 1
  br i1 %flag{j}, label %error, label %write{j}
write{j}:
  %v{j} = extractvalue {pair} %pair{j}, 0
  %dst{j} = getelementptr {t}, ptr %out, i64 {idx}
  store {t} %v{j}, ptr %dst{j}
"""
            return text + f"""  %next = add i64 %i, {u}
  %done = icmp eq i64 %next, %n
  br i1 %done, label %end, label %loop
error:
  %k = phi i64 {", ".join(errors)}
  ret i64 %k
end:
  ret i64 %next
}}
"""
        ll = self.work / "checked.ll"
        all_maps = "".join(kernel(op, ty, u) for op in ("add", "sub")
                           for ty in ("u32", "i32", "u64", "i64") for u in (1, 2, 4))
        example = kernel("sub", "i64", 2).replace("@sub_i64_2", "@NAME")
        ll.write_text(all_maps + example.replace("NAME", "alias").replace(" noalias", "")
                      + example.replace("NAME", "index").replace("[ %i1, %write0 ]", "[ %i, %write0 ]")
                      + example.replace("NAME", "partial").replace("icmp eq", "icmp uge"))
        fs = scan(ll)["findings"]
        self.assertEqual(len(fs), 27)
        for f in fs:
            spec = f["rewrite_spec"]
            name = f["symbol"]
            if name in ("alias", "index", "partial"):
                self.assertFalse(spec["can_rewrite_loop"], name)
                continue
            key, unroll = name.rsplit("_", 1)
            self.assertTrue(spec["cert_ready"], name)
            self.assertEqual(f["details"]["unroll"], int(unroll))
            self.assertEqual(spec["cert_key"], "checked:" + key)
            self.assertEqual(spec["live_outs"], [{"name": "%next", "ty": "i64",
                                                   "edge": "normal", "value": "%n"}])
            self.assertEqual(spec["exit_mode"], "split_ult_len")
            self.assertEqual((spec["overflow_exit_bb"], spec["normal_exit_bb"]), ("error", "end"))
            self.assertEqual([a["name"] for a in spec["ssa_args"]], ["%a", "%b", "%out", "%n"])

    def test_wrapping_sum_and_trip_bounds(self):
        template = """
define TYPE @NAME(ptr %a, i64 %n) {
entry:
  %mask = and i64 %n, 7
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %a0 = phi TYPE [ 0, %entry ], [ %sum, %loop ]
  %p = getelementptr TYPE, ptr %a, i64 %i
  %v = load TYPE, ptr %p
  %sum = add TYPE %v, %a0
  %next = add i64 %i, 1
  %done = icmp eq i64 %next, LIMIT
  br i1 %done, label %exit, label %loop
exit:
  %r = phi TYPE [ %sum, %loop ]
  ret TYPE %r
}
"""
        def code(name, limit="%n", ty="i32"):
            return template.replace("TYPE", ty).replace("NAME", name).replace("LIMIT", limit)
        ll = self.work / "sums.ll"
        ll.write_text(code("plain") + code("short", "15") + code("boundary", "16")
                      + code("masked", "%mask") + code("long", "%mask").replace(", 7", ", 31")
                      + code("seed").replace("i32 [ 0,", "i32 [ 1,")
                      + code("direct", ty="i64").replace(
                          "%r = phi i64 [ %sum, %loop ]\n  ret i64 %r", "ret i64 %sum")
                      + code("poison").replace("add i32", "add nsw i32"))
        fs = {f["symbol"]: f for f in scan(ll)["findings"]}
        self.assertEqual(len(fs), 8)
        self.assertFalse(fs.pop("poison")["class"].startswith("reduce:"))
        for name, f in fs.items():
            self.assertEqual(f["class"], "reduce:sum_u64_wrapping" if name == "direct"
                             else "reduce:sum_u32_wrapping")
            if name in ("short", "masked"):
                self.assertFalse(f["actionable"])
                self.assertEqual(f["cost_gate"], "remainder_epilogue")
                self.assertIsNone(f["rewrite_spec"])
            else:
                self.assertTrue(f["actionable"])
                spec = f["rewrite_spec"]
                self.assertEqual(spec["cert_ready"], name != "seed")
                self.assertEqual(spec["exit_mode"], "single")

    def test_lookup_requires_every_byte(self):
        ll = self.work / "lookup.ll"
        table = bytearray(range(256))
        for c, y in zip(b"ACGTUMRWSYKVHDBN", b"TGCAAKYWSRMBDHVN", strict=True):
            table[c] = table[c + 32] = y
        template = """
@tab = private constant [256 x i8] c"DATA"
define void @opaque(ptr %src, ptr %dst, i64 %n) {
entry:
  %last = add i64 %n, -1
  br label %h
h:
  %i = phi i64 [ 0, %entry ], [ %next, %h ]
  %rev = sub i64 %last, %i
  %a = getelementptr i8, ptr %src, i64 %rev
  %b = getelementptr i8, ptr %dst, i64 %i
  %x = load i8, ptr %a
  %k = zext i8 %x to i64
  %p = getelementptr i8, ptr @tab, i64 %k
  %y = load i8, ptr %p
  store i8 %y, ptr %b
  %next = add i64 %i, 1
  %stop = icmp eq i64 %next, %n
  br i1 %stop, label %done, label %h
done:
  ret void
}
"""
        for cert in ("lut:dna_revcomp", "lut:byte_table_revmap"):
            ll.write_text(template.replace("DATA", "".join(f"\\{v:02X}" for v in table)))
            self.assertEqual(scan(ll)["findings"][0]["rewrite_spec"]["cert_key"], cert)
            table[254] ^= 1
        iupac = bytearray(range(256))
        for c, y in zip(b"AGCTYRWSKMDVHBNagctyrwskmdvhbn", b"TCGARYWSMKHBDVNtcgarywsmkhbdvn", strict=True):
            iupac[c] = y
        for cert in ("lut:iupac_revcomp_u8", "lut:byte_table_revmap"):
            ll.write_text(template.replace("DATA", "".join(f"\\{v:02X}" for v in iupac)))
            self.assertEqual(scan(ll)["findings"][0]["rewrite_spec"]["cert_key"], cert)
            iupac[254] ^= 1

    def test_vector_reductions_and_gate(self):
        path = self.work / "packed.ll"
        template = """
define <N x i64> @NAME(ptr %x, ptr %y, i64 %n) {
entry:
  br label %h
h:
  %i = phi i64 [ 0, %entry ], [ %next, %h ]
  %s = phi <N x i64> [ zeroinitializer, %entry ], [ %sum, %h ]
  %a = getelementptr i64, ptr %x, i64 %i
  %b = getelementptr i64, ptr %y, i64 %i
  %u = load <N x i64>, ptr %a
  %v = load <N x i64>, ptr %b
  %mix = xor <N x i64> %u, %v
  %p = call <N x i64> @llvm.ctpop.vNi64(<N x i64> %mix)
  %sum = add <N x i64> %s, %p
  %next = add i64 %i, N
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %h
exit:
  ret <N x i64> %sum
}
"""
        narrow = template.replace("NAME", "small").replace("N", "2")
        path.write_text(narrow + template.replace("NAME", "large").replace("N", "4")
                        + narrow.replace("@small", "@decoy").replace("xor <", "sub <"))
        data = scan(path, "--census")
        self.assertEqual(data["census"]["popcnt_i64"], [0, 2])
        self.assertEqual([(f["class"], f["llvm_vec_width"], f["actionable"])
                          for f in data["findings"]], [("bitset:xor_popcnt_u64", 128, True),
                                                       ("bitset:xor_popcnt_u64", 256, False)])

    def test_rewrite_guards(self):
        ll = self.work / "rewrite.ll"
        template = """
define internal fastcc void @NAME(ptr noalias %out, ptr noalias %buf, i64 %n, double %m) {
entry:
  br label %head
head:
  %i = phi i64 [ 0, %entry ], [ %j, %head ]
  %a = getelementptr double, ptr %buf, i64 %i
  %b = getelementptr double, ptr %out, i64 %i
  %x = load double, ptr %a
  %y = load double, ptr %b
  %p = fmul double %x, %m
  %z = fadd double %p, %y
  store double %z, ptr %b
  %j = add i64 %i, 1
  %done = icmp eq i64 %j, %n
  br i1 %done, label %end, label %head
end:
  ret void
}
"""
        ll.write_text(template.replace("NAME", "clean")
                      + template.replace("NAME", "alias").replace(" noalias", "")
                      + template.replace("NAME", "escape").replace("ret void", "store double %z, ptr %out\n  ret void")
                      + template.replace("NAME", "partial").replace("[ 0,", "[ 1,")
                      + template.replace("NAME", "two").replace("  br label %head",
                          "  br i1 true, label %head, label %other\nother:\n  br label %head")
                      .replace("[ 0, %entry ]", "[ 0, %entry ], [ 0, %other ]"))
        specs = {f["symbol"]: f["rewrite_spec"] for f in scan(ll)["findings"]}
        self.assertEqual(set(specs), {"clean", "alias", "escape", "partial", "two"})
        self.assertEqual([k for k, v in specs.items() if v["can_rewrite_loop"]], ["clean"])
        self.assertFalse(specs["alias"]["noalias_safe"])
        self.assertIsNone(specs["two"]["preheader_bb"])
        clean = specs["clean"]
        self.assertEqual([clean[k] for k in ("preheader_bb", "header_bb", "exit_bb", "result_phi")],
                         ["entry", "head", "end", None])
        self.assertEqual(clean["cert_key"], "fp:fma_saxpy_f64")
        self.assertEqual(clean["ssa_args"], [{"name": "%out", "ty": "ptr"},
                         {"name": "%buf", "ty": "ptr"}, {"name": "%n", "ty": "i64"},
                         {"name": "%m", "ty": "double"}])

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
        self.assertEqual(laws["adler"]["bits"], 32)
        self.assertEqual(next(f["elem_bits"] for f in data["reports"][0]["findings"]
                              if f["symbol"] == "adler"), 8)
        self.assertEqual(laws["capped"]["absorber"], "k")
        self.assertEqual(laws["capped"]["merge"], "sat_add")
        self.assertIsNone(laws["wrap"]["merge"])
        self.assertEqual(laws["small"]["bits"], 16)
        self.assertEqual(laws["small"]["absorber"], 32768)
        self.assertEqual(laws["proj"]["pre_map"], ["and", "elem", 4294967294])
        self.assertEqual(laws["proj"]["merge"], "add")
        for bits in (8, 16, 32, 64):
            law = laws[f"mapped{bits}"]
            self.assertEqual((law["bits"], law["merge"], law["pre_map"]),
                             (bits, "add", ["mul", "elem", "elem"]))
        for name, kind in [("adler", "adler32"), ("both", "min_max"), ("moments", "sum_sq"),
                           ("signed_pair", "signed_min_max")]:
            self.assertEqual(laws[name]["merge"], kind)
            self.assertEqual([q["result"] for q in laws[name]["evidence"]["queries"]], ["unsat"] * 3)
        self.assertEqual({q["law"] for q in laws["proj"]["evidence"]["queries"]
                          if q["result"] == "unsat"},
                         {"mapped_merge", "associativity", "singleton", "extension"})
        subprocess.run(args, check=True)
        warm = json.loads(path.read_text())
        self.assertEqual(warm["cache_hits"], len(data["laws"]))
        self.assertEqual(warm["laws"], data["laws"])

    def test_no_false_merge_for_state_dependent_map(self):
        if __package__:
            from . import pare_fold_search as search
        else:
            import pare_fold_search as search
        cube = ["mul", ["mul", "elem", "elem"], "elem"]
        law = search.discover(["add", ["sub", "acc", "elem"], cube], bits=64, pre_map=True)
        self.assertEqual((law["merge"], law["pre_map"]), ("add", ["sub", cube, "elem"]))
        trap = search.discover(["add", ["sub", "acc", "elem"], ["mul", "elem", "acc"]],
                               bits=8, pre_map=True)
        self.assertNotIn("pre_map", trap)
        self.assertFalse(trap["evidence"]["timed_out"])
        for kind in ("adler32", "sum_sq", "min_max"):
            result = search.discover_tuple(kind, bits=32, timeout_ms=0)
            self.assertIsNone(result["merge"])
            self.assertTrue(result["evidence"]["timed_out"])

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
        subprocess.run(["cargo", "pare", "scan", project, "--out", report], check=True, cwd=ROOT,
                       env=dict(os.environ, PARE_PYTHON=sys.executable))
        self.assertEqual(before, snapshot())
        data = json.loads(report.read_text())
        self.assertGreaterEqual(len(data["reports"]), 2)
        self.assertIn("bytes:count_byte", data["classes"])


class TrainControls(unittest.TestCase):
    def test_control_witnesses(self):
        # Integration tests can instantiate real loops in generic I/O.
        # No finding may be silently dropped based on its origin.
        for name in ("clap", "petgraph", "lz4_flex"):
            dest = ROOT.parent / "train25_harvest" / name / "monomorph"
            index = dest / "inputs.json"
            if not index.is_file():
                self.skipTest("build Train controls with pare_train_monomorph.py")
            data = json.loads(index.read_text())
            for mode in ("lib", "tests"):
                self.assertEqual(data[mode]["exit"], 0)
                self.assertTrue(data[mode]["files"])
                for file in data[mode]["files"]:
                    path = Path(file).resolve(strict=True)
                    self.assertTrue(path.is_relative_to(dest / "target"))
                    fs = scan(path)["findings"]
                    if name != "lz4_flex" or mode == "lib":
                        self.assertEqual(fs, [])
                        continue
                    for f in fs:
                        self.assertEqual(f["class"], "bytes:find_first_delim1")
                        spec = f["rewrite_spec"]
                        self.assertTrue(spec["cert_ready"])
                        self.assertEqual(spec["exit_mode"], "split_ult_len")
                        self.assertNotEqual(spec["early_exit_bb"], spec["exit_bb"])
                        self.assertIn("read_line", f["demangled_hint"])
                        text = next(fn.split("\n}")[0] for fn in path.read_text().split("\ndefine ")
                                    if "@" + f["symbol"] + "(" in fn.partition("\n")[0])
                        body = text.split("\n" + f["block"] + ":")[1].split("\n\n")[0]
                        self.assertRegex(body, r"(?m)(%[\w.]+) = load i8,.*\n  (%[\w.]+) = "
                                               r"icmp eq i8 \1, 10\n  br i1 \2, label %")
                        iv = re.search(r"(%[\w.]+) = phi i64 \[ (%[\w.]+),", body)
                        self.assertIsNotNone(iv)
                        self.assertRegex(text, rf"{re.escape(iv[2])} = add .*i64 {re.escape(iv[1])}, 1")
                        self.assertIn(f"[ {iv[1]}, %{f['block']} ]", text)


@unittest.skipUnless(HARVEST.is_dir(), "set PARE_IR_HARVEST to the six-crate LLVM 23 harvest")
class HarvestTests(unittest.TestCase):
    # Fixture-specific oracles live only in tests. Each artifact is a fresh
    # process. Time the scan before opening the fixture for witness checks.
    def test_cold_scans(self):
        limits = {"image-png": 50, "bstr": 50, "rust-bio": 150}
        for crate in (*limits, "lz4_flex", "candle-core", "arrow-arith"):
            if (HARVEST / "arrow-rs").is_dir():
                repo = {"arrow-arith": "arrow-rs", "candle-core": "candle"}.get(crate, crate)
                package = {"image-png": "png", "rust-bio": "bio"}.get(crate, crate)
                files = sorted((HARVEST / repo / "target/release/build" / package).glob("*/out/*.ll"))
            else:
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
                                                  "bytes:find_first_delim1": 2,
                                                  "bytes:find_first_nibble_lut": 6})
                        for f in fs:
                            if f["class"] == "bytes:hamming_u8":
                                self.assertIn("distance::hamming", f["demangled_hint"])
                                self.assertFalse(f["actionable"])
                    elif crate == "lz4_flex":
                        self.assertFalse(fs)
                    elif crate == "candle-core":
                        self.assertEqual(counts, {"fold:general_scalar": 1877, "fold:general_u32": 4,
                                                  "fp:dot_f32": 41, "fp:fma_map": 24,
                                                  "fp:dot_f64": 4, "fp:fma_affine_f64": 3,
                                                  "bytes:find_first_delim1": 6})
                        self.assertTrue(any("vec_dot_f32" in f["symbol"] and f["class"] == "fp:dot_f32"
                                            and f["llvm_vec_width"] == 256 for f in fs))
                        maps = [f for f in fs if f["class"] == "fp:fma_map"]
                        self.assertEqual(sum(f["details"]["relu"] for f in maps), 21)
                        self.assertEqual(sum(f["details"]["affine"] for f in maps), 3)
                        self.assertTrue(all(not f["actionable"] for f in fs if "fold_expr" in f))
                    elif crate == "arrow-arith":
                        self.assertEqual(counts, {"checked:overflow_map": 68,
                                                  "checked:add_i32": 14, "checked:sub_i32": 14,
                                                  "checked:add_i64": 40, "checked:sub_i64": 56,
                                                  "checked:add_u32": 4, "checked:sub_u32": 2,
                                                  "checked:add_u64": 4, "checked:sub_u64": 2,
                                                  "checked:overflow_reduce": 46})
                        for f in fs:
                            early = f["class"] != "checked:overflow_reduce"
                            self.assertEqual(f["details"]["early_exit"], early)
                            self.assertEqual("collect_overflowing" in f["symbol"], not early)
                            tail = ".epil" in f["block"]
                            self.assertEqual(f["actionable"], early and not tail)
                            if tail and early:
                                self.assertEqual(f["cost_gate"], "remainder_epilogue")
                            elif early and f["class"] != "checked:overflow_map":
                                spec = f["rewrite_spec"]
                                self.assertTrue(spec["cert_available"])
                                self.assertNotEqual(spec["normal_exit_bb"], spec["overflow_exit_bb"])
                                # These loops also spill to error-reporting slots.
                                self.assertFalse(spec["can_rewrite_loop"])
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
                if symbol not in symbols or not line[0].isalnum() and line[0] not in "_.$-":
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
                if f["class"] == "bytes:find_first_nibble_lut":
                    self.assertRegex(header, r"switch i8 |icmp ult i8 ")
                    self.assertEqual(len(bytes.fromhex(f["details"]["lut_hex"])), 32)
                    continue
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
                elif kind.startswith(("checked:add_u", "checked:sub_u")):
                    self.assertRegex(header, rf"icmp (ult|uge|ugt|ule) i{f['elem_bits']}")
                elif kind.startswith("checked:"):
                    self.assertIn("@llvm." + f["details"]["operation"] + ".with.overflow.", header)
                    self.assertIn("extractvalue ", header)
                elif kind == "fp:fma_affine_f64":
                    self.assertIn("double", header)
                    self.assertIn("store ", header)
                elif kind in ("fp:dot_f32", "fp:dot_f64"):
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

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
    for ty in ("i32", "u32", "i64"):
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
               for ty in ("i32", "u32", "i64")},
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
        for cert in ("lut:iupac_revcomp_u8", "lut:byte_table_revmap"):
            ll.write_text(template.replace("DATA", "".join(f"\\{v:02X}" for v in table)))
            self.assertEqual(scan(ll)["findings"][0]["rewrite_spec"]["cert_key"], cert)
            table[254] ^= 1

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
        subprocess.run(["cargo", "pare", "scan", project, "--out", report], check=True, cwd=ROOT)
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
                        self.assertFalse(f["rewrite_spec"]["can_rewrite_loop"])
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
                                                  "checked:overflow_reduce": 46})
                        for f in fs:
                            early = f["class"] != "checked:overflow_reduce"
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
                elif kind in ("checked:add_u32", "checked:sub_u32"):
                    self.assertRegex(header, r"icmp (ult|uge) i32")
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

#!/usr/bin/env python3
"""Live Pare wrapper tests for CodecOpt, BitPack and PixelMath on x86-64 Linux."""

import json
import math
import os
import signal
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import unittest
from unittest.mock import patch
from hashlib import sha256

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pare_cargo_wrap import build_wrapper
from pare_x86_codec_opt.shapes import SHAPES
from pare_x86_pixel_math import proof as pixel_proof
from test_pare_mathsynth_driver_e2e import FLAGS, MIXED, read, run
from test_pare_x86_bitpack import RUST_E2E_SOURCE

SCALAR = ["-Cno-vectorize-loops", "-Cno-vectorize-slp"]
BP = RUST_E2E_SOURCE.replace("#[no_mangle]", "#[inline(never)] #[no_mangle]") + r"""
static TWO: [u8; 256] = {
    let mut lut = [255; 256];
    let mut i = 0;
    while i < 4 {
        lut[b"ACGT"[i] as usize] = i as u8;
        i += 1;
    }
    lut
};
#[inline(never)] #[no_mangle]
pub unsafe fn pack_2bit_val(dst: *mut u8, src: *const u8, n: usize) -> usize {
    for i in 0..n {
        let a = TWO[*src.add(i*4) as usize];
        let b = TWO[*src.add(i*4+1) as usize];
        let c = TWO[*src.add(i*4+2) as usize];
        let d = TWO[*src.add(i*4+3) as usize];
        if a | b | c | d == 255 { return i; }
        *dst.add(i) = a | (b << 2) | (c << 4) | (d << 6);
    }
    n
}
"""
SWIZZLE = r"""
#[no_mangle] #[inline(never)]
pub unsafe fn rgba_bgra(dst: *mut u8, src: *const u8, n: usize) {
    for i in 0..n {
        let p = src.add(4*i);
        let q = dst.add(4*i);
        let (r,g,b,a) = (*p,*p.add(1),*p.add(2),*p.add(3));
        *q = b; *q.add(1) = g; *q.add(2) = r; *q.add(3) = a;
    }
}
"""
PM = SWIZZLE + r"""
#[no_mangle] #[inline(never)]
pub unsafe fn alpha_premul(dst: *mut u8, src: *const u8, n: usize) {
    for i in 0..n {
        let p = src.add(4*i);
        let q = dst.add(4*i);
        let (r,g,b,a) = (*p,*p.add(1),*p.add(2),*p.add(3));
        let mul = |x: u8| {
            let v = x as u16 * a as u16 + 128;
            ((v + (v >> 8)) >> 8) as u8
        };
        *q = mul(r); *q.add(1) = mul(g); *q.add(2) = mul(b); *q.add(3) = a;
    }
}

#[no_mangle] #[inline(never)]
pub unsafe fn png_avg_sub(dst: *mut u8, cur: *const u8, left: *const u8, up: *const u8, n: usize) {
    for i in 0..n {
        let avg = (*left.add(i) as u16 + *up.add(i) as u16) >> 1;
        *dst.add(i) = (*cur.add(i)).wrapping_sub(avg as u8);
    }
}

#[no_mangle] #[inline(never)]
pub unsafe fn ycbcr_rgb(dst: *mut u8, y: *const u8, cb: *const u8, cr: *const u8, n: usize) {
    for i in 0..n {
        let (y,u,v) = (*y.add(i) as i32, *cb.add(i) as i32, *cr.add(i) as i32);
        *dst.add(3*i)   = ((298*y + 409*v - 56992) >> 8).clamp(0,255) as u8;
        *dst.add(3*i+1) = ((298*y - 100*u - 208*v + 34784) >> 8).clamp(0,255) as u8;
        *dst.add(3*i+2) = ((298*y + 516*u - 70688) >> 8).clamp(0,255) as u8;
    }
}

#[no_mangle] #[inline(never)]
pub unsafe fn rgb_gray(dst: *mut u8, src: *const u8, n: usize) {
    for i in 0..n {
        let p = src.add(3*i);
        let (r,g,b) = (*p as i32,*p.add(1) as i32,*p.add(2) as i32);
        *dst.add(i) = ((77*r + 150*g + 29*b + 128) >> 8).clamp(0,255) as u8;
    }
}
"""


def idct():
    # Separable IDCT. Exercise the actual 8-point lifter on both axes
    # with fixed-point cosine coefficients and signed intermediate values.
    def coefficient(i, j):
        scale = math.sqrt(0.5) if not j else 1
        return round(128 * scale * math.cos(math.pi * (2 * i + 1) * j / 16))

    body = ["#[no_mangle] #[inline(never)] pub fn row(d: &mut [i32; 8], x: &[i32; 8]) {"]
    for i in range(8):
        terms = [f"x[{j}]*({coefficient(i,j)})" for j in range(8)]
        body.append(f"d[{i}] = (128 + {' + '.join(terms)}) >> 8;")
    return "\n".join(body) + r"""
}
pub fn idct_8x8(x: &[[i32; 8]; 8]) -> [[i32; 8]; 8] {
    let mut t = [[0; 8]; 8];
    for i in 0..8 { row(&mut t[i], &x[i]); }
    let mut out = [[0; 8]; 8];
    for i in 0..8 { row(&mut out[i], &std::array::from_fn(|j| t[j][i])); }
    std::array::from_fn(|i| std::array::from_fn(|j| out[j][i]))
}
"""


PM += idct()

REV = BP[BP.rindex("#[inline(never)]", 0, BP.index("fn e2e_revcomp_2bit")) : BP.index("static TWO")]
SAMPLE = REV + SWIZZLE
CHECK = r"""
    let input = std::hint::black_box((0..1024).map(|i| i as u8).collect::<Vec<_>>());
    let mut out = vec![0u8; 1024];
    e2e_revcomp_2bit(out.as_mut_ptr(),input.as_ptr(),input.len());
    for (i,x) in input.iter().rev().copied().enumerate() {
        let mut v = 0;
        for j in 0..4 {v |= ((x >> (2*j)) & 3) << (6-2*j);}
        assert_eq!(out[i], !v);
    }
    unsafe {rgba_bgra(out.as_mut_ptr(),input.as_ptr(),input.len()/4);}
    for (a,b) in input.chunks_exact(4).zip(out.chunks_exact(4)) {
        assert_eq!(b,[a[2],a[1],a[0],a[3]]);
    }
"""
BOTH = SAMPLE + "fn main() {" + CHECK + "}"
# Use the same Rust loops as the kernel suite, linked here by pare-rustc.
# Keep the checks in a separate crate to avoid rewriting the reference.
CODEC = SHAPES[SHAPES.index("const fn table_reflected") :].replace(
    "#[no_mangle]", "#[inline(never)] #[no_mangle]"
)
COPY = CODEC[
    CODEC.index("#[inline(never)]") : CODEC.index("#[inline(never)]", CODEC.index("fn a_ptr"))
]
RUNS = CODEC[: CODEC.index("// ---- Family A")] + CODEC[CODEC.index("// ---- Family B2") :]
COPY_CHECK = r"""
    let mut buf = std::hint::black_box([0u8; 1027]);
    buf[..3].copy_from_slice(b"abc");
    unsafe { a_ptr(buf.as_mut_ptr().add(3), std::hint::black_box(3), std::hint::black_box(1024)); }
    for (i, &v) in buf.iter().enumerate() { assert_eq!(v, b"abc"[i % 3]); }
"""
COPY_MAIN = COPY + "fn main() {" + COPY_CHECK + "}"
# The same reflected CRC is requested by both the standalone and fused loops.
FUSED_CHECK = r"""
    let mut dst = vec![0u8; data.len()];
    let fused = unsafe { b1_ref(bb(dst.as_mut_ptr()), bb(data.as_ptr()), bb(data.len()), !0) };
    assert_eq!(dst, data);
    assert_eq!(!fused, crc);
    let run = unsafe { b2_norm(bb(dst.as_mut_ptr()), bb(37), bb(data.len()), !0) };
    assert!(dst.iter().all(|&b| b == 37));
    let normal = unsafe { krn_crc32_bzip2_p64(0, bb(dst.as_ptr()), bb(dst.len())) };
    assert_eq!(!run, normal);
"""
ALL = (
    SAMPLE
    + CODEC
    + MIXED.replace("fn main() {", "fn main() {" + CHECK + COPY_CHECK).replace(
        'println!("{crc}");', FUSED_CHECK + 'println!("{crc}");'
    )
)
DISTANCES = (1, 2, 3, 4, 7, 8, 12, 16, 32, 64)
GUARDS = r"""
extern "C" {
    fn getpagesize() -> i32;
    fn mmap(p: *mut u8, n: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn mprotect(p: *mut u8, n: usize, prot: i32) -> i32;
    fn munmap(p: *mut u8, n: usize) -> i32;
}
fn check_distance(dist: usize) {
    unsafe {
        let page = getpagesize() as usize;
        let base = mmap(std::ptr::null_mut(), 3*page, 0, 0x22, -1, 0); // private anonymous, PROT_NONE
        assert_ne!(base as isize, -1);
        let start = base.add(page);
        assert_eq!(mprotect(start, page, 3), 0); // only the middle page is writable
        let seed: Vec<_> = (0..dist).map(|i| (i*73 + 19) as u8).collect();
        for n in 0..=257 {
            for pos in [dist, page - n] {
                let dst = start.add(pos);
                start.write_bytes(0xa5, page);
                dst.sub(dist).copy_from_nonoverlapping(seed.as_ptr(), dist);
                a_ptr(dst, dist, n);
                let full = std::slice::from_raw_parts(start, page);
                assert!(full[..pos-dist].iter().all(|&x| x == 0xa5));
                assert!(full[pos+n..].iter().all(|&x| x == 0xa5));
                for (i, &x) in full[pos-dist..pos+n].iter().enumerate() {
                    assert_eq!(x, seed[i % dist], "dist={dist} len={n} index={i}");
                }
            }
        }
        assert_eq!(munmap(base, 3*page), 0);
    }
}
"""
CODEC_ORACLE = GUARDS + r"""
use codecs::*;
fn main() {
    let mode = std::env::args().nth(1).unwrap();
    if let Ok(dist) = mode.parse() { return check_distance(dist); }
    let reflected = mode.ends_with("_ref");
    let run = mode.starts_with("b2");
    for n in (0..=257).chain([4096]) {
        for (from,to) in [(0,7), (8,0), (3,3), (0,n+1)] {
            let mut expected: Vec<_> = (0..2*n+16).map(|i| (i*37 + n) as u8).collect();
            let mut actual = expected.clone();
            let p = actual.as_mut_ptr();
            let seed = 0xf1357924 ^ n as u32;
            let byte = (n*19 + 23) as u8;
            let got = unsafe {
                let dst = p.add(to);
                match mode.as_str() {
                    "b1_ref" => b1_ref(dst, p.add(from), n, seed),
                    "b1_norm" => b1_norm(dst, p.add(from), n, seed),
                    "b2_ref" => b2_ref(dst, byte, n, seed),
                    "b2_norm" => b2_norm(dst, byte, n, seed),
                    _ => panic!(),
                }
            };
            // Sequential overlap semantics and an independent bit-at-a-time CRC.
            let mut crc = seed;
            for i in 0..n {
                let b = if run {byte} else {expected[from+i]};
                expected[to+i] = b;
                if reflected {
                    crc ^= b as u32;
                    for _ in 0..8 { crc = (crc>>1) ^ if crc&1 != 0 {0xedb88320} else {0}; }
                } else {
                    crc ^= (b as u32)<<24;
                    for _ in 0..8 { crc = (crc<<1) ^ if crc>>31 != 0 {0x04c11db7} else {0}; }
                }
            }
            assert_eq!(actual, expected);
            assert_eq!(got, crc, "{mode} len={n}");
        }
    }
}
"""


# The separately compiled driver returns the entire output (including
# sentinels and prefix lengths), so each run can be compared to plain rustc.
ORACLE = r"""
use bits::*;
use pixels::*;
use std::io::Write;
fn main() {
    let action = std::env::args().nth(1).unwrap();
    let mut stdout = std::io::stdout().lock();
    for n in [0,1,3,7,8,9,15,16,17,31,32,33,63,64,65,127,129,513] {
        let mut data: Vec<u8> = (0..8*n+64).map(|i| (i*73+i*i/19+9) as u8).collect();
        let mut dst = vec![0xa5u8; 8*n+64];
        let d = dst.as_mut_ptr();
        let p = data.as_mut_ptr();
        let mut done = n;
        unsafe {
            match action.as_str() {
                "pack_1bit" => e2e_pack_1bit_lsb(d,p,n),
                "pack_2bit_raw" => e2e_pack_2bit_lsb(d,p,n),
                "pack_2bit_val" | "pack_2bit_invalid" => {
                    for x in &mut data {*x=b"ACGT"[(*x&3) as usize];}
                    if n>0 && action.ends_with("invalid") {data[(n-1)*4+2]=b'?';}
                    done=pack_2bit_val(d,p,n);
                },
                "pack_4bit_hex_val" | "pack_4bit_invalid" => {
                    for x in &mut data {*x=b"0123456789aBcDeF"[(*x&15) as usize];}
                    if n>0 && action.ends_with("invalid") {data[(n/2)*2+1]=b'/';}
                    done=e2e_hex_decode(d,p,n);
                },
                "unpack_2bit" => e2e_unpack_2bit_lsb(d,p,n),
                "unpack_4bit_hex" => e2e_hex_encode(d,p,n),
                "perm_revcomp_2bit" => e2e_revcomp_2bit(d,p,n),
                "perm_forward" => e2e_bit_reverse(d,p,n),
                "bp_overlap" => e2e_revcomp_2bit(p.add(1),p,n),
                "pm_overlap" => rgba_bgra(p.add(1),p,n),
                "inplace" => rgba_bgra(p,p,n),
                "ycbcr_rgb" => ycbcr_rgb(d,p,p.add(n),p.add(2*n),n),
                "rgb_gray" => rgb_gray(d,p,n),
                "rgba_bgra" => rgba_bgra(d,p,n),
                "alpha_premul" => alpha_premul(d,p,n),
                "png_avg_sub" => png_avg_sub(d,p,p.add(n),p.add(2*n),n),
                "idct_8x8" => {
                    let a = std::array::from_fn(|i| std::array::from_fn(|j| {
                        (data[8*i+j] as i32-128)*(n as i32+1)
                    }));
                    for val in idct_8x8(&a).into_iter().flatten() {
                        stdout.write_all(&val.to_le_bytes()).unwrap();
                    }
                },
                _ => panic!(),
            }
        }
        stdout.write_all(&done.to_le_bytes()).unwrap();
        stdout.write_all(&data).unwrap();
        stdout.write_all(&dst).unwrap();
    }
}
"""
CASES = {
    "pack_1bit": "e2e_pack_1bit_lsb",
    "pack_2bit_raw": "e2e_pack_2bit_lsb",
    "pack_2bit_val": "pack_2bit_val",
    "pack_2bit_invalid": "pack_2bit_val",
    "pack_4bit_hex_val": "e2e_hex_decode",
    "pack_4bit_invalid": "e2e_hex_decode",
    "unpack_2bit": "e2e_unpack_2bit_lsb",
    "unpack_4bit_hex": "e2e_hex_encode",
    "perm_revcomp_2bit": "e2e_revcomp_2bit",
    "perm_forward": "e2e_bit_reverse",
    "bp_overlap": "e2e_revcomp_2bit",
    "pm_overlap": "rgba_bgra",
    "inplace": "rgba_bgra",
    "idct_8x8": "row",
    **{f: f for f in ("ycbcr_rgb", "rgb_gray", "rgba_bgra", "alpha_premul", "png_avg_sub")},
}
STAGES = ("cegis_vec", "loopsynth", "mathsynth", "codec_opt", "bitpack", "pixel_math")


class Driver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wrapper = build_wrapper()
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.cache = Path(os.environ.get("PARE_CACHE", cls.root / "cache")).absolute()
        cls.matrix = None
        cls.codec_matrix = None

    def env(self, auto=True, **opts):
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("PARE_", "RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "RUSTC_WRAPPER"))
        }
        if auto:
            env["PARE_AUTO"] = "1"
        env.update(PARE_CACHE=str(self.cache), PARE_STRICT="1", PARE_PYTHON=sys.executable)
        if "PARE_CODEC_OPT_KEY" in os.environ:
            env["PARE_CODEC_OPT_KEY"] = os.environ["PARE_CODEC_OPT_KEY"]
        env.update(opts)
        return env

    def audit(self, exe):
        lock = read(exe, ".pare-lock.json")
        raw = exe.read_bytes()
        self.assertEqual(lock["binary_sha256"], sha256(raw).hexdigest())
        names = sp.check_output(["nm", "--defined-only", exe], text=True)
        leaves = lock["leaves"]
        self.assertEqual(
            {l.split()[-1] for l in names.splitlines() if l.split()[-1].startswith("__pare_")},
            {v["symbol"] for v in leaves.values()},
        )
        for entry in leaves.values():
            self.assertEqual(entry["address"] % 32, 0)
            start = entry["offset"]
            self.assertEqual(
                sha256(raw[start : start + entry["size"]]).hexdigest(), entry["sha256"]
            )
            for name in ("bitpack", "pixel_math", "codec_opt", "mathsynth"):
                if name in entry:
                    proof = entry[name]
                    self.assertEqual(proof["sha256"], entry["sha256"])
                    for solver in ("bitwuzla", "z3"):
                        self.assertEqual(proof["machine"][solver], "unsat")
                    self.assertEqual(proof["antt"]["axioms"], "none")
        return leaves

    def libraries(self):
        if self.matrix is not None:
            return self.matrix
        sites = {}
        for mode in ("native", "standalone"):
            folder = self.root / mode
            folder.mkdir(exist_ok=True)
            args = []
            for name, source, stage in [("bits", BP, "bitpack"), ("pixels", PM, "pixel_math")]:
                src = folder / (name + ".rs")
                src.write_text(source)
                cmd = ["rustc", *FLAGS, *SCALAR, "--crate-type=rlib", src, "--out-dir", folder]
                env = self.env(False, PARE_BCE="0", PARE_SIMD="0", **{"PARE_" + stage.upper(): "1"})
                lib = folder / f"lib{name}.rlib"
                if mode == "native":
                    run(cmd, env)
                else:
                    run([self.wrapper, *cmd], env)
                    (mod,) = read(folder / name, ".pare-ir.json")["modules"]
                    sites.update({s["function"]: s["symbol"] for s in mod[stage + "_sites"]})
                    member = f"pare_{stage}_embedded.o"
                    obj = folder / member
                    obj.write_bytes(sp.check_output(["ar", "p", lib, member]))
                    self.assertEqual(
                        sha256(obj.read_bytes()).hexdigest(), mod[stage + "_object_sha256"]
                    )
                    symbols = sp.check_output(["readelf", "-Ws", obj], text=True)
                    groups = sp.check_output(["readelf", "--section-groups", obj], text=True)
                    for site in mod[stage + "_sites"]:
                        sym = site["symbol"]
                        self.assertRegex(symbols, rf"WEAK\s+HIDDEN\s+\d+\s+{sym}\b")
                        self.assertIn("[" + sym + "]", groups)
                args += ["--extern", f"{name}={lib}"]
            main = folder / "oracle.rs"
            main.write_text(ORACLE)
            cmd = ["rustc", *FLAGS, main, *args, "--out-dir", folder]
            if mode == "native":
                run(cmd, self.env(False))
            else:
                # Force a separate verifier process to recover specs from
                # the ELF with discovery off in this crate. Retain just
                # machine proofs, no sidecar spec registry.
                audit_cache = folder / "audit_cache"
                for stage in ("bitpack", "pixel_math"):
                    dest = audit_cache / stage
                    dest.mkdir(parents=True, exist_ok=True)
                    for proof in (self.cache / stage).glob("*.json"):
                        (dest / proof.name).write_bytes(proof.read_bytes())
                run(
                    [self.wrapper, *cmd],
                    self.env(
                        PARE_CRATES="bits,pixels",
                        PARE_BITPACK="0",
                        PARE_PIXEL_MATH="0",
                        PARE_CACHE=str(audit_cache),
                    ),
                )
        leaves = self.audit(self.root / "standalone/oracle")
        type(self).matrix = sites, leaves
        return self.matrix

    def differential(self, case):
        sites, leaves = self.libraries()
        sym = sites[CASES[case]]
        self.assertIn(sym, leaves)
        self.assertIn("bitpack" if sym.startswith("__pare_bp_") else "pixel_math", leaves[sym])
        expected, actual = [
            sp.check_output([self.root / mode / "oracle", case])
            for mode in ("native", "standalone")
        ]
        self.assertEqual(actual, expected, case)

    def compile(self, source=BOTH, *, flags=SCALAR, auto=True, fail=False, **opts):
        folder = self.root / self._testMethodName
        folder.mkdir(exist_ok=True)
        src = folder / "case.rs"
        src.write_text(source)
        exe = folder / "case"
        env = self.env(auto, PARE_CRATES="case", **opts)
        output = run(
            [self.wrapper, "rustc", *FLAGS, *flags, src, "--out-dir", folder], env, fail=fail
        )
        if fail:
            self.assertFalse(exe.exists())
            self.assertFalse(Path(str(exe) + ".pare-lock.json").exists())
            return output
        sp.run([exe], check=True, capture_output=True)
        return read(exe, ".pare-ir.json"), self.audit(exe)

    def codec_library(self):
        if self.codec_matrix is not None:
            return self.codec_matrix
        folder = self.root / "codec"
        folder.mkdir(exist_ok=True)
        src = folder / "codecs.rs"
        src.write_text(CODEC)
        env = self.env(False, PARE_CODEC_OPT="1", PARE_SIMD="0", PARE_BCE="0")
        run([self.wrapper, "rustc", *FLAGS, "--crate-type=rlib", src, "--out-dir", folder], env)
        (mod,) = read(folder / "codecs", ".pare-ir.json")["modules"]
        self.assertNotIn("mathsynth_sites", mod)
        lib = folder / "libcodecs.rlib"
        for stage, prefix in [("mathsynth", "__pare_ms_"), ("codec_opt", "__pare_co_")]:
            obj = folder / f"pare_{stage}_embedded.o"
            obj.write_bytes(sp.check_output(["ar", "p", lib, obj.name]))
            self.assertEqual(sha256(obj.read_bytes()).hexdigest(), mod[stage + "_object_sha256"])
            symbols = sp.check_output(["readelf", "-Ws", obj], text=True)
            groups = sp.check_output(["readelf", "--section-groups", obj], text=True)
            for info in mod["codec_opt_kernels"]:
                sym = info["symbol"]
                if sym.startswith(prefix):
                    self.assertRegex(symbols, rf"WEAK\s+HIDDEN\s+\d+\s+{sym}\b")
                    self.assertIn("[" + sym + "]", groups)
                    if stage == "mathsynth":
                        self.assertEqual(info["certified_by"], "pare_x86_math_synth.proof.certify")
        main = folder / "oracle.rs"
        main.write_text(CODEC_ORACLE)
        exe = folder / "oracle"
        # This consumer never scans IR. Audit both families from the ELF alone.
        run(
            [self.wrapper, "rustc", *FLAGS, main, "--extern", f"codecs={lib}", "--out-dir", folder],
            self.env(PARE_CRATES="codecs", PARE_CODEC_OPT="0", PARE_MATHSYNTH="0"),
        )
        leaves = self.audit(exe)
        type(self).codec_matrix = exe, mod["codec_opt_sites"], leaves
        return self.codec_matrix

    def codec_case(self, mode):
        exe, sites, leaves = self.codec_library()
        name = "a_ptr" if isinstance(mode, int) else mode
        site = next(s for s in sites if s["function"] == name)
        self.assertTrue(site["obligations"])
        self.assertTrue(site["transcript_sha256"])
        self.assertEqual(site["family"].rstrip("'"), name.split("_")[0].upper())
        prefixes = {"__pare_co_"} if name == "a_ptr" else {"__pare_ms_"}
        if name.startswith("b1"):
            prefixes.add("__pare_co_")
        for prefix in prefixes:
            self.assertTrue(any(s.startswith(prefix) for s in site["symbols"]))
        for symbol in site["symbols"]:
            stage = "codec_opt" if symbol.startswith("__pare_co_") else "mathsynth"
            self.assertIn(stage, leaves[symbol])
        sp.run([exe, str(mode)], check=True)

    def test_codec_ssse3(self):
        source = (
            COPY + GUARDS + f"fn main() {{ for d in {list(DISTANCES)} {{ check_distance(d); }} }}"
        )
        _, leaves = self.compile(
            source, flags=["-Ctarget-feature=-avx2,+ssse3"], auto=False, PARE_CODEC_OPT="1"
        )
        (info,) = [v["codec_opt"] for v in leaves.values() if "codec_opt" in v]
        self.assertEqual(info["spec"]["variant"], "ssse3")

    def test_codec_without_ssse3(self):
        report, leaves = self.compile(
            COPY_MAIN, flags=["-Ctarget-feature=-ssse3"], auto=False, PARE_CODEC_OPT="1"
        )
        self.assertFalse(report["modules"][0]["codec_opt_sites"])
        self.assertFalse(leaves)

    def test_disable_codec_only(self):
        report, leaves = self.compile(ALL, PARE_CODEC_OPT="0")
        (mod,) = report["modules"]
        self.assertNotIn("codec_opt_sites", mod)
        self.assertFalse(any("codec_opt" in v for v in leaves.values()))
        for stage in STAGES:
            if stage != "codec_opt":
                self.assertTrue(mod[stage + "_sites"], stage)
                self.assertTrue(any(stage in v for v in leaves.values()), stage)

    def test_codec_dedup_and_untouched_cgu(self):
        folder = self.root / self._testMethodName
        folder.mkdir()
        src = folder / "multi.rs"
        src.write_text(
            "pub mod operations {" + CODEC + MIXED.split("fn main()")[0] + "}"
            "pub mod scalar { #[no_mangle] pub fn rotate(x:u64)->u64 { x.rotate_left(7) } }"
        )
        args = ["rustc", *FLAGS, "-Ccodegen-units=4", "--crate-type=rlib", src, "--out-dir", folder]
        lib = folder / "libmulti.rlib"
        run(args, self.env(False))
        native = {
            name: sp.check_output(["ar", "p", lib, name])
            for name in sp.check_output(["ar", "t", lib], text=True).splitlines()
            if name.endswith(".rcgu.o")
        }
        run([self.wrapper, *args], self.env())
        modules = read(folder / "multi", ".pare-ir.json")["modules"]
        untouched = [m["member"] for m in modules if not m["compile_ns"]]
        self.assertTrue(untouched)
        for name in untouched:
            self.assertEqual(native[name], sp.check_output(["ar", "p", lib, name]))
        shared = {s["symbol"] for m in modules for s in m["mathsynth_sites"]} & {
            sym for m in modules for s in m["codec_opt_sites"] for sym in s["symbols"]
        }
        self.assertTrue(shared)
        # Inspect the archive before COMDAT folding could hide a duplicate.
        definitions = sp.check_output(
            ["nm", "-A", "--defined-only", lib], text=True, stderr=sp.DEVNULL
        ).splitlines()
        for symbol in shared:
            (row,) = [line for line in definitions if line.endswith(" " + symbol)]
            self.assertIn("pare_mathsynth_embedded.o", row)

    def test_codec_crc_without_mathsynth(self):
        src = RUNS + r"""
fn main() {
    let mut bytes = [1; 1024];
    let crc = unsafe { b2_norm(bytes.as_mut_ptr(), std::hint::black_box(0), bytes.len(), 0) };
    assert_eq!(crc, 0);
    assert_eq!(bytes, [0; 1024]);
}
"""
        report, leaves = self.compile(src, flags=[], PARE_MATHSYNTH="0")
        (mod,) = report["modules"]
        self.assertNotIn("mathsynth_sites", mod)
        self.assertTrue(mod["codec_opt_sites"])
        self.assertNotIn("codec_opt_object_sha256", mod)
        self.assertIn("mathsynth_object_sha256", mod)
        self.assertTrue(any("mathsynth" in v for v in leaves.values()))

    def test_codec_cold_failure(self):
        folder = self.root / self._testMethodName
        err = self.compile(
            COPY_MAIN,
            auto=False,
            fail=True,
            PARE_CODEC_OPT="1",
            PARE_STRICT="0",
            PARE_CACHE=str(folder),
            PARE_X86_MODEL=str(folder / "missing"),
        )
        self.assertIn("AnTT replay mismatch", err)
        self.assertFalse(list((folder / "codec_opt").glob("*.json")))

    def test_codec_bad_cache(self):
        _, _, leaves = self.codec_library()
        folder = self.root / self._testMethodName
        cache = folder / "codec_opt"
        cache.mkdir(parents=True)
        (info,) = [v["codec_opt"] for v in leaves.values() if "codec_opt" in v]
        self.assertEqual(info["spec"]["variant"], "avx2")
        key = f'{info["sha256"]}-{info["verifier_sha256"]}.json'
        bad = json.loads((self.cache / "codec_opt" / key).read_bytes())
        bad["info"]["machine"]["queries"] = 0
        (cache / key).write_text(json.dumps(bad))
        (folder / "case.pare-lock.json").write_text("stale")
        (folder / "case").write_text("stale")
        err = self.compile(
            COPY_MAIN,
            auto=False,
            fail=True,
            PARE_CODEC_OPT="1",
            PARE_STRICT="0",
            PARE_CACHE=str(folder),
        )
        self.assertIn("invalid codec proof cache entry", err)

    def test_codec_bad_crc_cache(self):
        _, _, leaves = self.codec_library()
        folder = self.root / self._testMethodName
        cache = folder / "math_synth"
        cache.mkdir(parents=True)
        for entry in leaves.values():
            if "mathsynth" in entry:
                info = entry["mathsynth"]
                key = f'{info["sha256"]}-{info["verifier_sha256"]}.json'
                (cache / key).write_text("{}")
        # Only the fill and CRC loops, so a cold copy proof cannot mask this failure.
        err = self.compile(
            RUNS + "fn main() {}",
            auto=False,
            fail=True,
            PARE_CODEC_OPT="1",
            PARE_STRICT="0",
            PARE_CACHE=str(folder),
            PARE_SIMD="0",
            PARE_BCE="0",
        )
        self.assertIn("invalid MathSynth proof cache", err)

    def test_codec_tamper(self):
        self.tamper(b"__pare_co_", codec=True)

    def test_codec_crc_tamper(self):
        self.tamper(b"__pare_ms_", codec=True)

    def mixed(self, lto):
        import zlib

        report, leaves = self.compile(
            ALL, flags=[*SCALAR, *([] if lto == "off" else ["-Clto=" + lto])]
        )
        self.assertEqual(report["lto_mode"], lto)
        (mod,) = [m for m in report["modules"] if m.get("bitpack_sites")]
        shared = {s["symbol"] for s in mod["mathsynth_sites"]} & {
            sym for s in mod["codec_opt_sites"] for sym in s["symbols"]
        }
        self.assertTrue(shared)
        text = Path(mod["ir"]).with_suffix(".pare-co.ll").read_text()
        for sym in shared:
            self.assertIn("mathsynth", leaves[sym])
            self.assertEqual(text.count("declare hidden i32 @" + sym + "("), 1)
        for before, after in zip(STAGES, STAGES[1:]):
            self.assertEqual(mod[before + "_sha256"], mod[after + "_input_sha256"])
        for stage in STAGES:
            self.assertTrue(any(stage in v for v in leaves.values()), stage)
        self.assertEqual(
            int(sp.check_output([self.root / self._testMethodName / "case"])),
            zlib.crc32(b"123456789" * 256),
        )

    def test_auto(self):
        self.mixed("off")

    def test_thin_lto(self):
        self.mixed("thin")

    def test_fat_lto(self):
        self.mixed("fat")

    def test_bitpack_only(self):
        report, leaves = self.compile(auto=False, PARE_BITPACK="1")
        self.assertTrue(any("bitpack" in v for v in leaves.values()))
        self.assertNotIn("pixel_math_sites", report["modules"][0])

    def test_pixel_only(self):
        report, leaves = self.compile(auto=False, PARE_PIXEL_MATH="1")
        self.assertTrue(any("pixel_math" in v for v in leaves.values()))
        self.assertNotIn("bitpack_sites", report["modules"][0])

    def test_disable_bitpack(self):
        report, leaves = self.compile(PARE_BITPACK="0")
        self.assertNotIn("bitpack_sites", report["modules"][0])
        self.assertTrue(any("pixel_math" in v for v in leaves.values()))

    def test_disable_pixel_math(self):
        report, leaves = self.compile(PARE_PIXEL_MATH="0")
        self.assertNotIn("pixel_math_sites", report["modules"][0])
        self.assertTrue(any("bitpack" in v for v in leaves.values()))

    def test_no_avx2(self):
        _, leaves = self.compile(flags=[*SCALAR, "-Ctarget-feature=-avx2"])
        self.assertFalse(any("bitpack" in v or "pixel_math" in v for v in leaves.values()))

    def test_no_gfni(self):
        _, leaves = self.compile(flags=[*SCALAR, "-Ctarget-feature=-gfni"])
        self.assertTrue(any(k.startswith("__pare_bp_perm_rev_avx2") for k in leaves))
        self.assertTrue(
            all(
                "gfni" not in v["bitpack"]["required_features"]
                for v in leaves.values()
                if "bitpack" in v
            )
        )

    def test_same_bytes_different_features(self):
        # One-bit packing does not need BMI2, but the spec and symbol
        # include the feature profile. Share one cache across both links.
        source = BP[: BP.index("#[inline(never)]", BP.index("fn e2e_pack_1bit_lsb"))] + r"""
fn main() {
    let input = std::hint::black_box([1u8; 1024]);
    let mut out = [0;128];
    e2e_pack_1bit_lsb(out.as_mut_ptr(), input.as_ptr(), out.len());
    assert_eq!(out,[255;128]);
}"""
        profiles = []
        for feature in ("+bmi2", "-bmi2", "+bmi2"):
            _, leaves = self.compile(
                source,
                flags=[*SCALAR, "-Ctarget-feature=" + feature],
                auto=False,
                PARE_BITPACK="1",
                PARE_BCE="0",
                PARE_SIMD="0",
            )
            (info,) = [v["bitpack"] for v in leaves.values() if "bitpack" in v]
            profiles.append(info)
        self.assertEqual(profiles[0]["sha256"], profiles[1]["sha256"])
        self.assertNotEqual(profiles[0]["symbol"], profiles[1]["symbol"])
        self.assertEqual(profiles[0]["symbol"], profiles[2]["symbol"])
        self.assertTrue(profiles[2]["cache_hit"])

    def test_no_bmi2(self):
        unpack = BP[
            BP.index("static ALPHA_2BIT") : BP.rindex(
                "#[inline(never)]", 0, BP.index("fn e2e_bit_reverse")
            )
        ]
        _, leaves = self.compile(
            unpack + r"""
fn main() {
    let src=std::hint::black_box([0xe4u8; 97]);
    let mut dst=[0;388];
    e2e_unpack_2bit_lsb(dst.as_mut_ptr(),src.as_ptr(),97);
    assert_eq!(dst.as_slice(),b"ACGT".repeat(97));
}""",
            flags=[*SCALAR, "-Ctarget-feature=-bmi2"],
        )
        self.assertTrue(any(k.startswith("__pare_bp_unpack_k2_lsb_avx2") for k in leaves))

    def test_loop_ownership(self):
        report, leaves = self.compile(
            r"""
#[inline(never)] #[no_mangle]
pub fn invert(x:&mut [u8]) { x.iter_mut().for_each(|b| *b=255-*b); }
fn main(){let mut bytes=std::hint::black_box([1;1024]); invert(&mut bytes); assert_eq!(bytes,[254;1024]);}
""",
            flags=[*SCALAR, "-Cllvm-args=-unroll-runtime=false"],
        )
        (mod,) = report["modules"]
        (site,) = mod["cegis_vec_sites"]
        self.assertEqual(site["kind"], "lane_map")
        self.assertIn(site["symbol"], leaves)
        self.assertEqual(mod["bitpack_rejected"]["already_rewritten"], 1)
        self.assertEqual(mod["pixel_math_rejected"]["already rewritten"], 1)
        self.assertFalse(mod["bitpack_sites"] or mod["pixel_math_sites"])

    def test_vectorized(self):
        report, _ = self.compile(PM + "fn main() {}", flags=[])
        (mod,) = report["modules"]
        self.assertIn("already vectorized", mod["pixel_math_rejected"])
        self.assertFalse(mod["pixel_math_sites"])
        body = Path(mod["ir"]).read_text().split("@rgb_gray(", 1)[1].split("\n}", 1)[0]
        self.assertRegex(body, r"<\d+ x i\d+>")

    def test_cargo_transitive(self):
        self.cargo_transitive(SAMPLE, CHECK, ("bitpack", "pixel_math"))

    def test_cargo_transitive_codec(self):
        self.cargo_transitive(
            CODEC,
            COPY_CHECK + """
            let mut bytes = [0; 1024];
            let crc = unsafe { b2_ref(bytes.as_mut_ptr(), 0, bytes.len(), 0) };
            assert_eq!(crc, 0);
        """,
            ("codec_opt", "mathsynth"),
        )

    def cargo_transitive(self, library, check, stages):
        root = self.root / self._testMethodName
        for name, dep, src in [
            ("inner", "", library),
            ("middle", 'inner={path="../inner"}', "pub use inner::*;"),
            ("outer", 'middle={path="../middle"}', "use middle::*; fn main(){" + check + "}"),
        ]:
            folder = root / name
            (folder / "src").mkdir(parents=True)
            (folder / "Cargo.toml").write_text(
                f'[package]\nname="{name}"\nversion="0.1.0"\nedition="2021"\n[dependencies]\n{dep}\n'
            )
            (folder / "src" / ("main.rs" if name == "outer" else "lib.rs")).write_text(src)
        env = self.env(
            RUSTC_WRAPPER=str(self.wrapper),
            CARGO_TARGET_DIR=str(root / "target"),
            RUSTFLAGS=" ".join(["-Ctarget-cpu=native", *SCALAR]),
            PARE_CRATES="inner",
        )
        run(["cargo", "build", "--offline", "--release"], env, cwd=root / "outer")
        exe = root / "target/release/outer"
        sp.run([exe], check=True)
        (lock,) = (root / "target").rglob("outer.pare-lock.json")
        linked = Path(str(lock).removesuffix(".pare-lock.json"))
        self.assertEqual(linked.read_bytes(), exe.read_bytes())
        leaves = self.audit(linked)
        for stage in stages:
            self.assertTrue(any(stage in v for v in leaves.values()))

    def test_identity(self):
        folder = self.root / "identity"
        folder.mkdir()
        src = folder / "plain.rs"
        src.write_text("#[no_mangle] pub fn plain(x:u64)->u64 {x.rotate_left(7)}")
        out = folder / "libplain.rlib"
        for flags in ([], ["-Ccodegen-units=1"]):
            cmd = [
                "rustc",
                "--crate-type=rlib",
                "-O",
                "-Ctarget-cpu=native",
                *flags,
                src,
                "--out-dir",
                folder,
            ]
            run(cmd, self.env(False))
            native = out.read_bytes()
            for settings in (
                dict(PARE_AUTO="1"),
                dict(PARE_PIXEL_MATH="1"),
                dict(PARE_BITPACK="1"),
                dict(PARE_CODEC_OPT="1"),
            ):
                run([self.wrapper, *cmd], self.env(False, **settings))
                self.assertEqual(out.read_bytes(), native)
                for mod in read(folder / "plain", ".pare-ir.json")["modules"]:
                    self.assertFalse(mod["compile_ns"])

    def test_roundtrip(self):
        folder = self.root / self._testMethodName
        folder.mkdir()
        src = folder / "case.rs"
        src.write_text('fn main() {println!("{}", std::hint::black_box(17u64).rotate_left(5));}')
        cmd = ["rustc", *FLAGS, src, "--out-dir", folder]
        run(
            [self.wrapper, *cmd],
            self.env(False, PARE_ENABLE="1", PARE_MODE="ir", PARE_ROUNDTRIP="1"),
        )
        prior = read(folder / "case", ".pare-ir.json")["modules"][0]["object_sha256"]
        mod = self.compile(src.read_text(), flags=[], PARE_ROUNDTRIP="1")[0]["modules"][0]
        self.assertEqual(mod["object_sha256"], prior)
        self.assertFalse(any(k + "_sites" in mod for k in STAGES))

    def test_opt_out(self):
        src = self.root / "disabled.rs"
        src.write_text(BOTH)
        run([self.wrapper, "rustc", *FLAGS, src, "--out-dir", self.root], self.env(PARE_ENABLE="0"))
        sp.run([self.root / "disabled"], check=True)
        self.assertFalse(list(self.root.glob("disabled*.pare-*")))

    def test_invalid_flags(self):
        for name in ("PARE_BITPACK", "PARE_PIXEL_MATH", "PARE_CODEC_OPT"):
            err = self.compile("fn main() {}", fail=True, **{name: "invalid"})
            self.assertIn(name + " must be 0 or 1", err)

    def bad_cache(self, stage):
        _, leaves = self.libraries()
        folder = self.root / self._testMethodName
        cache = folder / stage
        cache.mkdir(parents=True)
        for leaf in leaves.values():
            if stage in leaf:
                info = leaf[stage]
                key = f'{info["sha256"]}-{info["verifier_sha256"]}.json'
                bad = json.loads((self.cache / stage / key).read_bytes())
                bad["size"] += 1
                (cache / key).write_text(json.dumps(bad, sort_keys=True))
        (folder / "case.pare-lock.json").write_text("stale")
        (folder / "case").write_text("stale")
        err = self.compile(
            auto=False,
            fail=True,
            PARE_STRICT="0",
            PARE_CACHE=str(folder),
            PARE_SIMD="0",
            PARE_BCE="0",
            **{"PARE_" + stage.upper(): "1"},
        )
        self.assertRegex(err, r"invalid (BitPack|PixelMath) proof cache")

    def test_bp_cache(self):
        self.bad_cache("bitpack")

    def test_pm_cache(self):
        self.bad_cache("pixel_math")

    def tamper(self, prefix, *, codec=False):
        # Corrupt the finished ELF after the real linker, before the audit.
        if codec:
            self.codec_library()
        else:
            self.libraries()
        folder = self.root / self._testMethodName
        folder.mkdir()
        linker = folder / "tamper.py"
        linker.write_text(f"""#!{sys.executable}
import sys, subprocess as sp
from pathlib import Path
sys.path.insert(0,{str(Path(__file__).resolve().parent)!r})
from kernel import extract
sp.run(["cc",*sys.argv[1:]],check=True)
exe=Path(sys.argv[sys.argv.index("-o")+1])
data=exe.read_bytes()
rows=sp.check_output(["nm","-S","--defined-only",exe]).splitlines()
_,size,_,sym=next(r.split() for r in rows if r.split()[-1].startswith({prefix!r}))
offset=extract(data,sym,int(size,16)).offset
with exe.open("r+b") as f:
    f.seek(offset)
    f.write(bytes([data[offset]^1]))
""")
        linker.chmod(0o700)
        deps = self.root / ("codec" if codec else "standalone")
        cmd = [
            self.wrapper,
            "rustc",
            *FLAGS,
            deps / "oracle.rs",
            "--out-dir",
            folder,
            "-Clinker=" + str(linker),
        ]
        for name in (("codecs",) if codec else ("bits", "pixels")):
            cmd += ["--extern", f"{name}={deps}/lib{name}.rlib"]
        lock = folder / "oracle.pare-lock.json"
        lock.write_text("stale")
        err = run(
            cmd,
            self.env(
                PARE_CRATES="codecs" if codec else "bits,pixels",
                PARE_PIXEL_MATH="0",
                PARE_BITPACK="0",
                PARE_CODEC_OPT="0",
                PARE_MATHSYNTH="0",
            ),
            fail=True,
        )
        self.assertIn("unexpected linked", err)
        self.assertFalse((folder / "oracle").exists())
        self.assertFalse(lock.exists())

    def test_bp_tamper(self):
        self.tamper(b"__pare_bp_")

    def test_pm_tamper(self):
        self.tamper(b"__pare_pm_")


class SolverBoundary(unittest.TestCase):
    def test_discard_crashed_pixel_proof(self):
        query = "(set-logic QF_BV) (assert false)"
        partial = json.dumps(
            dict(bitwuzla="unsat", z3="unsat", smt2_sha256=sha256(query.encode()).hexdigest())
        ).encode()
        for fault in (signal.SIGSEGV, signal.SIGABRT):
            crash = sp.CompletedProcess([], -fault, stdout=partial, stderr=b"interrupted")
            with patch.object(pixel_proof.subprocess, "run", return_value=crash) as worker:
                with self.assertRaisesRegex(ValueError, "interrupted"):
                    pixel_proof.dual(query)
                self.assertEqual(worker.call_count, 2)

    def test_reject_mismatched_pixel_proof(self):
        bad = sp.CompletedProcess(
            [], 0, stdout=b'{"bitwuzla":"unsat","z3":"unsat","smt2_sha256":"stale"}'
        )
        with patch.object(pixel_proof.subprocess, "run", return_value=bad):
            with self.assertRaisesRegex(ValueError, "different query"):
                pixel_proof.dual("(set-logic QF_BV) (assert true)")


def runtime_test(case):
    def test(self):
        self.differential(case)

    return test


for case in CASES:
    setattr(Driver, "test_runtime_" + case, runtime_test(case))


def codec_test(mode):
    def test(self):
        self.codec_case(mode)

    return test


for mode in (*DISTANCES, "b1_ref", "b1_norm", "b2_ref", "b2_norm"):
    setattr(Driver, f"test_codec_{mode}", codec_test(mode))


if __name__ == "__main__":
    unittest.main()

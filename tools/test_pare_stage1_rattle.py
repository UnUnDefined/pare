"""Differential, guard-page and negative tests for the linked Stage-1 indexers.

Set PARE_STAGE1_OUT to the output root of pare_stage1_rattle.py to check its
certificates and rerun the linked tests. If virtual address space is limited,
set PARE_STAGE1_BOUNDARY=0 to omit the two sparse 4 GiB inputs.
"""

import json
import os
import subprocess
import sys
import unittest
from hashlib import sha256
from pathlib import Path

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import kernel
import pare_bytes_rattle as scanners
import pare_series_rattle as shared

# Compile this into the same ELF used for proof and timing. The oracle walks
# *every* source position and also checks the part of out beyond the result.
DIFFERENTIAL = r"""
fn differential() {
    const KEYS: [u8; @N@] = @KEYS@;
    const UNTOUCHED: u32 = u32::MAX;

    fn check(src: &[u8], keys: [u8; @N@], out: &mut [u32]) {
        out.fill(UNTOUCHED);
        let count = pare(src, keys, out);
        let mut want = 0;
        for (i, b) in src.iter().enumerate() {
            if keys.contains(b) {
                assert_eq!(out[want], i as u32, "n={} keys={keys:?} rank={want}", src.len());
                want += 1;
            }
        }
        assert_eq!(count, want, "n={} keys={keys:?}", src.len());
        assert!(out[want..].iter().all(|&x| x == UNTOUCHED));
    }

    unsafe extern "C" {
        fn getpagesize() -> i32;
        fn mmap(p: *mut u8, n: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
        fn mprotect(p: *mut u8, n: usize, prot: i32) -> i32;
        fn munmap(p: *mut u8, n: usize) -> i32;
    }

    // Sparse Linux mappings exercise the highest index, the signed boundary,
    // and a full 31-byte tail without allocating 20 GiB of physical memory.
    fn sparse_boundary() {
        let n = 1usize << 32;
        let hits = [0u32, 31, 32, 0x7fff_ffff, 0x8000_0000, 0xffff_ffdf,
                    0xffff_ffe0, 0xffff_fffe, u32::MAX];
        unsafe {
            // MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, zero initialized.
            let p = mmap(std::ptr::null_mut(), n * 5, 3, 0x4022, -1, 0);
            assert_ne!(p as isize, -1);
            let src = std::slice::from_raw_parts_mut(p, n);
            let out = std::slice::from_raw_parts_mut(p.add(n).cast::<u32>(), n);
            for i in hits { src[i as usize] = 0xff; }
            for trim in [0, 1] {
                let expected = &hits[..hits.len() - trim];
                out[..hits.len()+1].fill(0x5555_5555);
                let count = pare(&src[..n-trim], [0xff; @N@], &mut out[..n-trim]);
                assert_eq!(count, expected.len());
                assert_eq!(&out[..count], expected);
                assert_eq!(out[count], 0x5555_5555);
            }
            assert_eq!(munmap(p, n * 5), 0);
        }
    }

    // The input and output each have a page between two inaccessible guards.
    // Anonymous zeroes let us leave the input read-only for the entire test.
    fn page_edges() -> usize {
        let mut cases = 0;
        unsafe {
            let page = getpagesize() as usize;
            assert!(page >= 300 * 4);
            let base = mmap(std::ptr::null_mut(), 5 * page, 0, 0x22, -1, 0);
            assert_ne!(base as isize, -1);
            let read = base.add(page);
            let write = base.add(3 * page);
            assert_eq!(mprotect(read, page, 1), 0);
            assert_eq!(mprotect(write, page, 3), 0);
            let input = std::slice::from_raw_parts(read, page);
            let output = std::slice::from_raw_parts_mut(write.cast::<u32>(), page / 4);
            for n in 0..=300 {
                for src in [&input[..n], &input[page - n..]] {
                    for start in [0, output.len() - n] {
                        for keys in [KEYS, [1; @N@]] {
                            check(src, keys, &mut output[start..start + n]);
                            cases += 1;
                        }
                    }
                }
            }
            assert_eq!(munmap(base, 5 * page), 0);
        }
        cases
    }

    let mut shapes = 0;
    let mut singletons = 0;
    let mut data = [0u8; 363];
    let mut indices = [UNTOUCHED; 318];
    for n in 0..=300 {
        for off in 0..64 {
            let s = &mut data[off..off+n];
            let start = off % 16 + 1;
            let out = &mut indices[start..start+n];
            shapes += 1;
            s.fill(b'x');
            check(s, KEYS, out);
            for k in KEYS {
                for j in 0..n {
                    s[j] = k;
                    check(s, KEYS, out);
                    s[j] = b'x';
                    singletons += 1;
                }
            }
            s.fill(0xff);
            check(s, [0xff; @N@], out); // duplicate delimiters count once
            for (i, b) in s.iter_mut().enumerate() { *b = KEYS[i % KEYS.len()]; }
            check(s, KEYS, out);
            for b in s.iter_mut().skip(off % 2).step_by(2) { *b = b'x'; }
            check(s, KEYS, out);
            // Vary all keys, including high-bit bytes. Irregular masks cross
            // chunk boundaries and can leave hits in the scalar tail.
            let keys = KEYS.map(|k| k.wrapping_add((off + n) as u8));
            for (i, b) in s.iter_mut().enumerate() {
                *b = if (i * 37 + off) % 17 < 4 {
                    keys[(i ^ off) % KEYS.len()]
                } else {
                    (i * 113 + off) as u8
                };
            }
            check(s, keys, out);
            assert_eq!(indices[start - 1], UNTOUCHED);
            assert_eq!(indices[start + n], UNTOUCHED);
            indices.fill(UNTOUCHED);
        }
    }

    let mut masks = 0;
    for base in [0, 16, 24] {
        for mask in 0..=u16::MAX {
            let mut s = [b'x'; 64];
            for j in 0..16 {
                if mask >> j & 1 != 0 { s[base+j] = KEYS[j % KEYS.len()]; }
            }
            check(&s, KEYS, &mut indices[..64]);
            masks += 1;
        }
    }
    let mut buf = vec![0; (4 << 20) + 31];
    let mut output = vec![0; buf.len()];
    let mut long = 0;
    for stride in [1, 8, 256] {
        buf.fill(b'x');
        for (j, b) in buf.iter_mut().skip(stride - 1).step_by(stride).enumerate() {
            *b = KEYS[j % KEYS.len()];
        }
        check(&buf, KEYS, &mut output);
        long += 1;
    }
    let guarded = page_edges();
    let boundary = if std::env::var("PARE_STAGE1_BOUNDARY").as_deref() == Ok("0") {
        0
    } else {
        sparse_boundary();
        2
    };
    println!("shapes={shapes} singletons={singletons} guarded={guarded} masks={masks} long={long} boundary={boundary}");
}
"""


def differential_rust(kind):
    """Use byte extremes as delimiters so signedness and zero-extension matter."""
    n, keys = {
        "index_delim2_u32": (2, "[0, 0xff]"),
        "index_delim4_u32": (4, "[0, 0x7f, 0x80, 0xff]"),
    }[kind]
    return DIFFERENTIAL.replace("@N@", str(n)).replace("@KEYS@", keys)


def differential(out, kind, *, save=True, cpu=0):
    """Exercise the exact linked symbol in a child process, including page faults."""
    raw = subprocess.check_output(
        ["taskset", "-c", str(cpu), "./bench", "--test"], cwd=out, text=True, timeout=180
    )
    if save:
        (out / "differential.log").write_text(raw)
    n = {"index_delim2_u32": 2, "index_delim4_u32": 4}[kind]
    counts = {
        "shapes": 301 * 64,
        "singletons": sum(range(301)) * 64 * n,
        "guarded": 301 * 2 * 2 * 2,
        "masks": 3 * 65536,
        "long": 3,
        "boundary": 0 if os.environ.get("PARE_STAGE1_BOUNDARY") == "0" else 2,
    }
    if " ".join(f"{k}={v}" for k, v in counts.items()) not in raw.splitlines():
        raise AssertionError(f"incomplete differential run for {kind}\n{raw}")
    return counts


def mutations(kind):
    """One instruction change per semantic control, with its expected failed theorem."""
    import pare_stage1_rattle as stage1

    mask, bit, out = stage1.registers(kind)
    store = f"store size32 (indexed {out} rax size32 0) {bit}"
    tail = "cmp_low size8 rcx (mem (indexed rdi r10 size8 0))"
    yield (
        "delimiter",
        "implements",
        "vpbroadcast size8 9 (vreg 9)",
        "vpbroadcast size8 9 (vreg 8)",
    )
    yield "movemask", "blocks", f"vpmovmsk size8 {mask} 0", f"vpmovmsk size8 {mask} 4"
    yield "blsr", "drain", f"blsr {mask} (reg {mask})", f"blsi {mask} (reg {mask})"
    yield "tzcnt", "drain", f"tzcnt {bit} (reg {mask})", f"popcnt {bit} (reg {mask})"
    yield "store-offset", "drain", store, store.replace("size32 0)", "size32 4)")
    yield "store-stride", "drain", store, store.replace("rax size32", "rax size16")
    yield "tail", "tail", tail, tail.replace("rcx", "rdx")


def controls(out, kind, found, *, width=32, symbol=None):
    """Check original proof terms against each changed program, never executing it.

    scanners.reject drops the encoding proof for Code mutations. It requires
    the intended antt refusal and independently checks the new and proved
    kernel TypeMismatch errors (--kernel both stops on the first failure).
    """
    import pare_stage1_rattle as stage1

    ops = stage1.instructions(kind, width)
    if shared.code_module(ops) != (out / "src/Code.antt").read_text():
        raise AssertionError(f"the checked instructions for {kind} changed")

    results = []
    cases = list(mutations(kind))
    if width == 64:
        cases.extend([
            ("upper-mask", "blocks", "vpmovmsk size8 r9 1", "vpmovmsk size8 r9 0"),
            ("shift", "blocks", "shl r9 32", "shl r9 31"),
        ])
    for name, target, before, after in cases:
        if ops.count(before) != 1 or before == after:
            raise AssertionError(f"bad mutation site for {name}: {before}")
        altered = ops.copy()
        altered[ops.index(before)] = after
        result = scanners.reject(out, name, target, shared.code_module(altered), "Code")
        results.append(dict(result, edits={before: after}))

    # Flip a bit *inside the linked symbol*, then reread the symbol via kernel.py.
    elf = bytearray((out / "bench").read_bytes())
    elf[found.offset + len(found.code) - 1] ^= 1
    symbol = (symbol or "pare_" + kind).encode()
    changed = kernel.extract(bytes(elf), symbol, len(found.code)).code
    if changed != found.code[:-1] + bytes([found.code[-1] ^ 1]):
        raise AssertionError(f"unexpected linked mutation for {kind}")
    result = scanners.reject(
        out, "elf-byte", "encoding", shared.linked_module(changed), "Linked"
    )
    results.append(dict(result, edits={"last byte": "xor 1"}))
    return results


class Stage1Test(unittest.TestCase):
    def test_vector_body(self):
        import pare_stage1_rattle as stage1

        for kind, n in (("index_delim4_u32", 4), ("index_delim2_u32", 2)):
            with self.subTest(kind=kind):
                ops = stage1.instructions(kind)
                top = ops.index("label 0")
                broadcasts = [op for op in ops if op.startswith("vpbroadcast ")]
                self.assertEqual(
                    broadcasts,
                    [f"vpbroadcast size8 {i} (vreg {i})" for i in range(8, 8 + n)],
                )
                self.assertTrue(all(ops.index(op) < top for op in broadcasts))
                self.assertEqual(ops.count("mov r11 (mem (at rsp 8))"), int(n == 4))
                for prefix, count in (
                    ("vpcmpeq size8 ", n),
                    ("vor size8 ", n - 1),
                    ("vpmovmsk size8 ", 1),
                    ("tzcnt ", 1),
                    ("blsr ", 1),
                    ("store size32 ", 2),
                ):
                    self.assertEqual(
                        sum(op.startswith(prefix) for op in ops), count, prefix
                    )
                for name, _, before, after in mutations(kind):
                    self.assertEqual(ops.count(before), 1, name)
                    self.assertNotEqual(before, after, name)

    @unittest.skipUnless(
        os.environ.get("PARE_STAGE1_OUT"), "set PARE_STAGE1_OUT for linked tests"
    )
    def test_certificates(self):
        """Read artifacts, re-extract linked code, verify checker evidence and rerun the ELF."""
        import pare_cert_store
        import pare_stage1_rattle as stage1

        for kind in stage1.KINDS:
            with self.subTest(kind=kind):
                out = Path(os.environ["PARE_STAGE1_OUT"]) / kind
                meta = json.loads((out / "verification.json").read_text())
                symbol = "pare_" + kind
                self.assertEqual(meta["symbol"], symbol)
                self.assertEqual(meta["axioms"], [])
                self.assertEqual(meta["rattle"], stage1.proof.REV)
                for key, path in (
                    ("antt_sha256", scanners.BINS / "antt"),
                    ("antt_core_sha256", scanners.BINS / "antt-core"),
                    ("elf_sha256", out / "bench"),
                    ("proof_sha256", out / "cache/Rattle.Proof.oantt"),
                    ("bridge_sha256", out / "cache/Rattle.Bridge.oantt"),
                    ("stage1_sha256", out / "cache/Rattle.Stage1.oantt"),
                ):
                    self.assertEqual(
                        meta[key], sha256(path.read_bytes()).hexdigest(), key
                    )
                self.assertRegex(meta["bridge_statement"], r"^[a-f0-9]{64}$")
                self.assertEqual(meta["affinity"], 0)
                self.assertEqual(meta["rustflags"], shared.RUST_FLAGS)
                self.assertEqual(
                    (out / "src/Code.antt").read_text(),
                    shared.code_module(stage1.instructions(kind)),
                )
                self.assertEqual(
                    (out / "src/Proof.antt").read_text(), stage1.proof_source(kind)
                )
                self.assertEqual(
                    (out / "src/Bridge.antt").read_text(),
                    stage1.bridge(kind, (out / "code.bin").read_bytes()),
                )
                for module in ("Stage1", "Bytes"):
                    self.assertEqual(
                        (out / f"src/{module}.antt").read_bytes(),
                        (
                            stage1.proof.ROOT / f"proof/synthesis/{module}.antt"
                        ).read_bytes(),
                    )
                lemmas = {"movemask", "tzcnt", "blsr", "empty", "store"}
                self.assertEqual(meta["lemmas"], dict.fromkeys(lemmas, "unsat"))
                for lemma in lemmas:
                    check = subprocess.check_output(
                        ["z3", out / "smt" / f"{lemma}.smt2"], timeout=35, text=True
                    )
                    self.assertEqual(check.strip(), "unsat")
                n = stage1.arity(kind)
                params = "".join(f", d{i}: u8" for i in range(n))
                abi = f"src: *const u8, len: usize{params}, out: *mut u32 -> usize"
                cert = pare_cert_store._extract_beyond_cert(
                    "stage1:" + kind, "stage1", abi, out, symbol
                )
                self.assertEqual(
                    bytes.fromhex(cert["bytes_hex"]), (out / "code.bin").read_bytes()
                )
                self.assertEqual(cert["bytes_sha256"], meta["symbol_sha256"])
                log = (out / "antt-core.log").read_text()
                self.assertIn(meta["bridge_statement"], log)
                for verdict in (
                    "kernel: new",
                    "kernel: proved",
                    "axioms: none",
                    "\npassed",
                ):
                    self.assertIn(verdict, log)
                names = {
                    "delimiter",
                    "movemask",
                    "tail",
                    "tzcnt",
                    "blsr",
                    "store-offset",
                    "store-stride",
                    "elf-byte",
                }
                self.assertCountEqual(
                    [item["name"] for item in meta["controls"]], names
                )
                for item in meta["controls"]:
                    name = item["name"]
                    front = (out / f"{name}.antt.log").read_text()
                    self.assertIn(item["antt"], front)
                    self.assertIn(f"in `{item['target']}`", front)
                    for mode, engine in (("both", "new"), ("proved", "proved")):
                        self.assertEqual(item[mode], "TypeMismatch")
                        log = (out / f"{name}.{mode}.log").read_text()
                        self.assertIn("kernel: " + engine, log)
                        self.assertIn("TypeMismatch", log)
                        self.assertIn("." + item["target"], log)
                differential(out, kind, save=False)


if __name__ == "__main__":
    unittest.main()

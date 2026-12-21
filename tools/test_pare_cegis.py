"""Integration tests for the on-demand verifier, using fresh rustc definitions."""

import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pare_cegis as pc

# Source bodies only. Neither IR nor machine bytes are fixture inputs.
CASES = (
    (8, False, 2, "(b ^ k0).wrapping_add(k1)"),
    (8, False, 0, "if b >= b'a' && b <= b'z' { b - 32 } else { b }"),
    (8, False, 0, "if b >= 48 && b <= 57 { b ^ 0x20 } else { b | 1 }"),
    (32, False, 2, "((b & 0x00ff_ffff).wrapping_add(k0)).min(k1)"),
    (8, True, 2, "b.wrapping_add(k0) ^ k1"),
)


def fresh():
    return "f" + uuid.uuid4().hex


def compile_ir(case, directory):
    bits, separate, count, expr = case
    name = fresh()
    t = f"u{bits}"
    args = f"dst: *mut {t}"
    walk = "for p in core::slice::from_raw_parts_mut(dst,n).iter_mut() { let b = *p;"
    if separate:
        # Thin reference arguments give LLVM noalias on both pointers. Each
        # test supplies the entire backing arrays, even for a zero-length call.
        capacity = 65536 // (bits // 8)
        args = f"dst: &mut [{t}; {capacity}], src: &[{t}; {capacity}]"
        walk = (
            "for (p,&b) in core::slice::from_raw_parts_mut(dst.as_mut_ptr(),n).iter_mut()"
            ".zip(core::slice::from_raw_parts(src.as_ptr(),n)) {"
        )
    args += ", n: usize" + "".join(f", k{i}: {t}" for i in range(count))
    rust = f"""#[unsafe(no_mangle)]
pub unsafe extern "C" fn {name}({args}) {{
    unsafe {{
        {walk}
            *p = {expr};
        }}
    }}
}}
"""
    flags = ["rustc", "--edition=2024", "--crate-type=lib", "-O", "-"]
    ir = subprocess.check_output([*flags, "--emit=llvm-ir", "-o", "-"], cwd=directory, input=rust.encode())
    subprocess.run(
        [*flags, "-C", "target-cpu=native", "--emit=obj", "-o", "ref.o"],
        cwd=directory,
        input=rust.encode(),
        check=True,
    )
    return name, ir


def harness(loop, reference):
    w = loop.bits
    t = f"u{w}"
    src = "src.as_ptr().add(64).cast(), " if loop.separate else ""
    arguments = ", ".join(
        [
            ("*const " if arg.startswith("src") else "*mut ") + t
            for arg in loop.abi_sig.split(", ")
            if "*" in arg
        ]
        + ["usize"]
        + [t] * loop.count
    )
    keys = "".join(f", _keys[{i}]" for i in range(loop.count))
    return f"""
use std::hint::black_box;
use std::time::Instant;
type Leaf = unsafe extern "C" fn({arguments});
unsafe extern "C" {{
    fn {loop.symbol}({loop.abi_sig});
    fn {reference}({loop.abi_sig});
}}

#[repr(align(64))]
#[derive(Clone)]
struct Buf([u8; 65536 + 192]);

fn main() {{
    assert!(std::is_x86_feature_detected!("avx2"));
    const L: usize = 65536 / {w//8};
    let mut seed = 42u64;
    let mut original = Buf([0; 65536 + 192]);
    for v in &mut original.0 {{
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        *v = seed as u8;
    }}
    for j in 0..256 {{ original.0[64+j] = j as u8; }}
    let mut source = original.clone();
    source.0.reverse();
    let src = &source.0;
    let call = |fun: Leaf, dst: &mut Buf, off: usize, n: usize, _keys: [{t};4]| unsafe {{
        fun(dst.0.as_mut_ptr().add(off).cast(), {src}n{keys});
    }};
    for n in [0,1,7,8,9,15,16,17,31,32,33,63,64,65,257,4096,L] {{
        let bytes = n * {w//8};
        for skew in 0..32 {{
            let off = 64 + skew;
            let keys = match skew {{
                0 => [0;4], 1 => [{t}::MAX;4],
                _ => [({t}::MAX).wrapping_sub((skew as {t}).wrapping_mul(65)),
                      (skew as {t}).wrapping_mul(53), 163, 115],
            }};
            let mut rhs = original.clone();
            let mut lhs = Buf([0xab; 65536+192]);
            lhs.0[off..off+bytes].copy_from_slice(&original.0[64..64+bytes]);
            call({reference}, &mut rhs, 64, n, keys);
            call({loop.symbol}, &mut lhs, off, n, keys);
            assert_eq!(&lhs.0[off..off+bytes], &rhs.0[64..64+bytes], "n={{n}} skew={{skew}}");
            assert!(lhs.0[..off].iter().chain(&lhs.0[off+bytes..]).all(|b| *b == 0xab));
        }}
    }}
    assert!(src.iter().eq(original.0.iter().rev()));
    let sample = |fun: Leaf, buf: &mut Buf| {{
        let f = black_box(fun);
        let begin = Instant::now();
        for _ in 0..512 {{
            call(f, black_box(buf), 64, L, [137, 251, 19, 43]);
        }}
        black_box(&buf.0);
        begin.elapsed().as_nanos()
    }};
    let mut a = original.clone();
    let mut b = original.clone();
    sample({reference}, &mut a);
    sample({loop.symbol}, &mut b);
    for i in 0..21 {{
        let pair = if i%2 == 0 {{
            (sample({reference}, &mut a), sample({loop.symbol}, &mut b))
        }} else {{
            let y = sample({loop.symbol}, &mut b);
            (sample({reference}, &mut a), y)
        }};
        assert_eq!(a.0,b.0);
        println!("{{}} {{}}",pair.0,pair.1);
    }}
}}
"""


def paired(root, loop, reference, entry):
    subprocess.run(
        [
            "rustc",
            "--edition=2024",
            "-O",
            "-C",
            "target-cpu=native",
            "-C",
            "link-arg=ref.o",
            "-C",
            "link-arg=verified/kernel.o",
            "-o",
            "timing",
            "-",
        ],
        input=harness(loop, reference),
        text=True,
        cwd=root,
        check=True,
    )
    code = bytes.fromhex(entry["bytes_hex"])
    actual = pc.kernel.extract((root / "timing").read_bytes(), loop.symbol.encode(), len(code))
    if actual.code != code or actual.address % 64:
        raise AssertionError("linked benchmark mismatch")
    output = subprocess.check_output(["taskset", "-c", "0", "./timing"], text=True, cwd=root)
    samples = [tuple(map(int, row.split())) for row in output.splitlines()]
    if len(samples) != 21 or min(min(p) for p in samples) <= 0:
        raise AssertionError("missing timing pair")
    return statistics.median(a / b for a, b in samples)


def raw_loop(op, separate=False, extra="", decl=""):
    symbol = fresh()
    source = "%src" if separate else "%dst"
    params = "ptr %dst, ptr %src" if separate else "ptr %dst"
    return f"""{decl}
define void @{symbol}({params}, i64 %n) {{
entry:
  %empty = icmp eq i64 %n, 0
  br i1 %empty, label %done, label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %r = getelementptr i8, ptr {source}, i64 %i
  %p = getelementptr i8, ptr %dst, i64 %i
  %x = load i8, ptr %r
  {extra}
  %y = {op}
  store i8 %y, ptr %p
  %next = add i64 %i, 1
  %exit = icmp eq i64 %next, %n
  br i1 %exit, label %done, label %loop
done:
  ret void
}}
"""


class SynthTests(unittest.TestCase):
    def test_traps(self):
        call = fresh()
        valid = raw_loop("add i8 %x, 1")
        self.assertEqual(pc.lift_loop(valid).bits, 8)
        bad = [
            (
                raw_loop("add i8 %x, 1", extra=f"call void @{call}()", decl=f"declare void @{call}()"),
                "untrusted_call",
            ),
            (
                valid.replace(
                    "%x = load i8, ptr %r",
                    "%prev = getelementptr i8, ptr %r, i64 -1\n" "  %x = load i8, ptr %prev",
                ),
                "cross_lane",
            ),
            (raw_loop("add i8 %x, 1", True), "missing_noalias"),
            (raw_loop("shl i8 %x, 8"), "shift_range"),
            (valid.replace("store i8", "store volatile i8"), "volatile_or_atomic"),
            (raw_loop("mul i8 %x, 3"), "unsupported_mul"),
            (valid.replace("i64 %i, 1", "i64 %i, 2"), "index_step"),
            (valid.replace("icmp eq i64 %n,", "icmp ne i64 %n,"), "trip_count|incomplete_coverage"),
        ]
        with tempfile.TemporaryDirectory() as td:
            for raw, reason in bad:
                with self.subTest(reason=reason), self.assertRaisesRegex(pc.Reject, reason):
                    pc.synthesize(raw, cache_dir=td)
            self.assertFalse(list(Path(td).iterdir()))

    def test_vector_path_disagreement(self):
        with tempfile.TemporaryDirectory() as td:
            _, raw = compile_ir(CASES[0], td)
            changed = raw.replace(b" xor <", b" sub <", 1)
            self.assertNotEqual(raw, changed)
            with self.assertRaisesRegex(pc.Reject, "inconsistent_lanes"):
                pc.synthesize(changed, cache_dir=td)

    def test_range(self):
        expr = raw_loop(
            "select i1 %test, i8 %a, i8 %x",
            extra="""
  %below = icmp ule i8 %x, 122
  %above = icmp uge i8 %x, 97
  %test = and i1 %above, %below
  %a = sub i8 %x, 32""",
        )
        loop = pc.lift_loop(expr)
        dag = pc.synthesize_avx2_dag(loop)
        self.assertIn("sgt", repr(dag))
        pc.verify_spec(loop, pc.spec_module(loop, dag))
        self.assertEqual(loop.loop_sha256, pc.lift_loop(expr.replace("%x", "%renamed")).loop_sha256)

    def check_mutations(self, directory, loop, entry):
        root = pc.synthesize_avx2_dag(loop)
        ops, _ = pc.schedule(loop, root, entry["unroll"])
        self.assertEqual(pc.shared.code_module(ops), (directory / "src/Code.antt").read_text())
        # Check a different vector ALU operation against the identical functional
        # specification. Omit Bridge from semantic replay to isolate the failure.
        changed = ops.copy()
        j = next(j for j, op in enumerate(ops) if op.startswith(("vpadd ", "vxor ", "vand ")))
        name = ops[j].split()[0]
        changed[j] = ops[j].replace(name, "vxor" if name != "vxor" else "vpadd")
        tail = ops.copy()
        tail[tail.index("inc rax")] = "add rax (imm 2)"
        for target, mutant in (("blocks", changed), ("singles", tail)):
            result = pc.tune.wave3.scans.reject(
                directory, target, target, pc.shared.code_module(mutant), "Code"
            )
            self.assertEqual(result["proved"], "TypeMismatch")
        elf = bytearray((directory / "bench").read_bytes())
        size = len(bytes.fromhex(entry["bytes_hex"]))
        symbol = loop.symbol.encode()
        found = pc.kernel.extract(elf, symbol, size)
        elf[found.offset + size - 1] ^= 1
        damaged = pc.kernel.extract(elf, symbol, size)
        self.assertNotEqual(found.code, damaged.code)
        result = pc.tune.wave3.scans.reject(
            directory, "elf", "encoding", pc.shared.linked_module(damaged.code), "Linked"
        )
        self.assertEqual(result["proved"], "TypeMismatch")
        with self.assertRaisesRegex(pc.Reject, "spec_counterexample"):
            pc.verify_spec(loop, pc.spec_module(loop, ("xor", root, 1)))

    def check_cache(self, root, raw, entry):
        times = []
        for _ in range(31):
            start = time.perf_counter_ns()
            warm = pc.synthesize(raw)
            times.append((time.perf_counter_ns() - start) / 1e6)
            self.assertEqual(warm, entry)
        median = statistics.median(times)
        self.assertLess(median, 1)
        path = root / (entry["loop_sha256"] + ".json")
        valid = json.loads(path.read_bytes())
        changed = bytearray.fromhex(entry["bytes_hex"])
        changed[len(changed) // 2] ^= 1
        for edit in (
            dict(bytes_hex=changed.hex()),
            dict(axioms="unknown"),
            dict(loop_sha256="0" * 64),
            dict(bytes_hex=changed.hex(), bytes_sha256=pc.sha(changed)),
        ):
            path.write_text(json.dumps(dict(valid, **edit)))
            with self.assertRaisesRegex(pc.Reject, "cache_integrity"):
                pc.synthesize(raw)
        return median

    def test_stack_argument_and_signed_words(self):
        case = (
            32,
            True,
            4,
            "(((b as i32) >> 3).max(k0 as i32).min(k1 as i32) as u32)" ".wrapping_add(k2) ^ k3",
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            reference, raw = compile_ir(case, root)
            loop = pc.lift_loop(raw)
            entry = pc.synthesize(raw, cache_dir=root, artifacts=root / "verified")
            self.assertGreater(paired(root, loop, reference, entry), 0)

    def test_rust_maps(self):
        for i, case in enumerate(CASES, 1):
            with self.subTest(case=i), tempfile.TemporaryDirectory() as td, patch.dict(
                os.environ, PARE_SYNTH_CACHE=td
            ):
                root = Path(td)
                name, ir = compile_ir(case, root)
                loop = pc.lift_loop(ir)
                self.assertEqual((loop.bits, loop.separate, loop.count), case[:3])
                out = root / "verified"
                entry = pc.synthesize(ir, artifacts=out)
                self.assertEqual(entry["axioms"], "none")
                self.assertEqual(entry["cegis"]["verdict"], "UNSAT")
                self.assertEqual(set(entry["candidates"]), {"1", "2"})
                self.assertEqual(entry["uica_rkl_cycles_per_32b"], min(entry["candidates"].values()))
                self.check_mutations(out, loop, entry)
                warm = self.check_cache(root, ir, entry)
                speed = paired(root, loop, name, entry)
                print(
                    f"case={i} synth_ms={entry['synth_ms']:.1f} antt_ms={entry['antt_ms']:.1f} "
                    f"warm_ms={warm:.3f} RKL={entry['uica_rkl_cycles_per_32b']:.3f} "
                    f"CPU0={speed:.3f}x unroll={entry['unroll']} mutations=4/4",
                    flush=True,
                )


if __name__ == "__main__":
    unittest.main()

"""Synthetic proofs, adversarial IR, and optional native CPU-0 measurements."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import pare_inline_vec as vec
else:
    import pare_inline_vec as vec


SCAN = b"""define i64 @scan(ptr noundef nonnull %p, i64 noundef %n) {
entry:
 %empty = icmp eq i64 %n, 0
 br i1 %empty, label %end, label %head
head:
 %i = phi i64 [0, %entry], [%next, %latch]
 %addr = getelementptr inbounds nuw i8, ptr %p, i64 %i
 %byte = load i8, ptr %addr
 %hit = icmp eq i8 %byte, 10
 br i1 %hit, label %found, label %latch
latch:
 %next = add nuw i64 %i, 1
 %done = icmp eq i64 %next, %n
 br i1 %done, label %end, label %head
found:
 ret i64 %i
end:
 ret i64 %n
}
"""
FACTS = {"scan": [(0, 1, 1)]}
FIXED = b"""define void @f(ptr noundef dereferenceable(64) %p, i64 noundef %n) {
entry:
 %buf = alloca [16 x i32], align 4
 %ok = icmp ule i64 %n, 16
 br i1 %ok, label %access, label %end
access:
 %x = load i8, ptr %p
 br label %end
end:
 ret void
}
"""
GLOBAL = (b"@data = private constant [16 x i32] zeroinitializer\n"
          + FIXED.replace(b"load i8, ptr %p", b"load i8, ptr @data"))


class Deref(unittest.TestCase):
    def check(self, raw, name, length, source):
        out, plan = vec.apply_inline_vec(raw, "f", name, length, 4, passes="")
        site, = plan["sites"]
        self.assertEqual(site["source"], source)
        self.assertEqual(site["proof"]["solver"], "both")
        self.assertEqual(site["proof"]["status"], "proved_unsat")
        self.assertIn(b'"dereferenceable"(ptr ' + name.encode(), out)
        self.assertEqual(json.loads(json.dumps(plan)), plan)
        with vec.llvm.module(out):
            pass
        return out

    def test_stack(self):
        out = self.check(FIXED, "%buf", 16, "alloca")
        self.assertIn(b'"dereferenceable"(ptr %buf, i64 64)', out)

    def test_global(self):
        self.check(GLOBAL, "@data", 16, "global")

    def test_param(self):
        self.check(FIXED, "%p", 16, "parameter")

    def test_bounded_dynamic(self):
        for raw, name, kind in [(GLOBAL, "@data", "global"), (FIXED, "%buf", "alloca"),
                                (FIXED, "%p", "parameter")]:
            out = self.check(raw, name, "%n", kind)
            self.assertLess(out.index(b"access:"), out.index(b"mul i64 %n, 4"))

    def test_manifest_by_name(self):
        manifest = vec.bind_mir_slice_manifest(SCAN, {"scan": [("%p", "%n", 1)]})
        out, plan = vec.apply_inline_vec(SCAN, mir_slices=manifest, passes="")
        self.assertEqual(len(plan["sites"]), 1)
        self.assertIn(b'call void @llvm.assume(i1 true) [ "dereferenceable"(ptr %p, i64 %n) ]', out)

    def test_bound_json(self):
        data = vec.bind_mir_slice_manifest(SCAN, FACTS)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "facts.json"
            path.write_text(json.dumps(data))
            plan = vec.prove_deref_inline_vec(SCAN, mir_slices=path)
            self.assertEqual(plan["sites"][0]["source"], "mir_slice")

    def test_inline_avx2(self):
        out, plan = vec.apply_inline_vec(SCAN, mir_slices=vec.bind_mir_slice_manifest(SCAN, FACTS))
        self.assertEqual(plan["sites"][0]["source"], "mir_slice")
        self.assertRegex(out, rb"load <\d+ x i8>")


class DerefTraps(unittest.TestCase):
    def reject(self, raw, name="%p", length=17, size=4, reason="counterexample"):
        out, plan = vec.apply_inline_vec(raw, "f", name, length, size)
        self.assertEqual(out, raw)
        self.assertEqual(plan["sites"], [])
        self.assertEqual(plan["diagnostics"][0]["reason"], reason)

    def test_stale_manifest(self):
        data = vec.bind_mir_slice_manifest(SCAN, FACTS)
        with self.assertRaisesRegex(vec.Reject, "stale_manifest"):
            vec.apply_inline_vec(SCAN + b"\n", mir_slices=data)

    def test_i1_unbound_plain_dict_manifest_rejected(self):
        """I1 regression: plain-dict manifests without IR digest binding MUST be rejected."""
        with self.assertRaisesRegex(vec.Reject, "unbound_manifest"):
            vec.apply_inline_vec(SCAN, mir_slices=FACTS)
        with self.assertRaisesRegex(vec.Reject, "unbound_manifest"):
            vec.prove_deref_inline_vec(SCAN, mir_slices=FACTS)
        with self.assertRaisesRegex(vec.Reject, "unbound_manifest"):
            vec.apply_inline_vec(SCAN, mir_slices={})
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "unbound.json"
            path.write_text(json.dumps(FACTS))
            with self.assertRaisesRegex(vec.Reject, "unbound_manifest"):
                vec.prove_deref_inline_vec(SCAN, mir_slices=path)

    def test_i1_cross_build_slice_to_nonnull_rejected(self):
        """I1 regression (Fable a03): fn f(&[u8]) manifest MUST be rejected on unsafe fn f(NonNull<u8>, usize)."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            v1_rs = root / "v1.rs"
            v2_rs = root / "v2.rs"
            v1_rs.write_text(
                "#[no_mangle]\n"
                "pub fn f(s: &[u8]) -> usize {\n"
                "    let mut i = 0;\n"
                "    while i < s.len() { if s[i] == 0 { break; } i += 1; }\n"
                "    i\n"
                "}\n"
            )
            v2_rs.write_text(
                "use std::ptr::NonNull;\n"
                "#[no_mangle]\n"
                "pub unsafe fn f(p: NonNull<u8>, max: usize) -> usize {\n"
                "    let mut i = 0;\n"
                "    while i < max { if *p.as_ptr().add(i) == 0 { break; } i += 1; }\n"
                "    i\n"
                "}\n"
            )
            mir1, ir1 = vec.compile_mir(v1_rs)
            _, ir2 = vec.compile_mir(v2_rs)
            facts1 = vec.match_mir_slice_facts(mir1, ir1)
            self.assertEqual(facts1.get("f"), [(0, 1, 1)])
            with self.assertRaisesRegex(vec.Reject, "unbound_manifest"):
                vec.apply_inline_vec(ir2, mir_slices=facts1)
            bound1 = vec.bind_mir_slice_manifest(ir1, facts1)
            with self.assertRaisesRegex(vec.Reject, "stale_manifest"):
                vec.apply_inline_vec(ir2, mir_slices=bound1)

    def test_unbounded_parameter(self):
        self.reject(FIXED.replace(b"ule i64", b"ne i64"), length="%n", reason="unbounded_length")

    def test_dynamic_alloca(self):
        raw = FIXED.replace(b"[16 x i32], align", b"[16 x i32], i64 %n, align")
        self.reject(raw, "%buf", 1, reason="dynamic_alloca")

    def test_one_past_stack(self):
        self.reject(FIXED, "%buf")

    def test_one_past_global(self):
        self.reject(GLOBAL, "@data")

    def test_one_past_param(self):
        self.reject(FIXED)

    def test_modular_wrap(self):
        self.reject(FIXED, length=1 << 62)

    def test_dynamic_off_by_one(self):
        self.reject(FIXED.replace(b"%n, 16", b"%n, 17"), length="%n")

    def test_not_dereferenceable_or_null(self):
        self.reject(FIXED.replace(b"able(", b"able_or_null("), reason="unproved_pointer")

    def test_mutable_global(self):
        self.reject(GLOBAL.replace(b"private constant", b"private global"), "@data",
                    reason="mutable_or_external")

    def test_lifetime(self):
        raw = b"declare void @llvm.lifetime.start.p0(ptr captures(none))\n" + FIXED.replace(
            b" %x =", b" call void @llvm.lifetime.start.p0(ptr %buf)\n %x =")
        self.reject(raw, "%buf", 16, reason="lifetime")

    def test_free_before_guard(self):
        raw = b"declare void @release(ptr)\n" + FIXED.replace(
            b" %ok =", b" call void @release(ptr %p)\n %ok =")
        self.reject(raw, length="%n", reason="entry_call")

    def test_pointer_shape_is_not_proof(self):
        self.assertEqual(vec.apply_inline_vec(SCAN)[0], SCAN)

    def test_wrong_abi(self):
        for raw, rows in [(SCAN.replace(b"nonnull ", b""), FACTS["scan"]),
                          (SCAN.replace(b"noundef ", b""), FACTS["scan"]),
                          (SCAN, [(0, 1, 4)]), (SCAN, [(0, 1, 0)]),
                          (SCAN, [(1, 0, 1)]), (SCAN, [(0, 1, 1)] * 2)]:
            with self.subTest(rows=rows):
                manifest = vec.bind_mir_slice_manifest(raw, {"scan": rows})
                self.assertEqual(vec.apply_inline_vec(raw, mir_slices=manifest)[0], raw)

    def test_reject_unknown(self):
        manifest = vec.bind_mir_slice_manifest(SCAN, FACTS)
        with patch.object(vec.bce.solver, "solve", side_effect=vec.Reject("solver_unknown_or_timeout")):
            self.assertEqual(vec.apply_inline_vec(SCAN, mir_slices=manifest)[0], SCAN)


PUSH = b"""declare void @RawVec_grow_one(ptr)
define void @append(i64 noundef %initial, i64 noundef %cap, i64 noundef %n, ptr %vec, ptr %out) {
entry:
 %go = icmp ne i64 %n, 0
 br i1 %go, label %head, label %exit
head:
 %i = phi i64 [0, %entry], [%next, %write]
 %len = phi i64 [%initial, %entry], [%plus, %write]
 %full = icmp eq i64 %len, %cap
 br i1 %full, label %cold, label %write
cold:
 call void @RawVec_grow_one(ptr %vec)
 br label %write
write:
 %addr = getelementptr i8, ptr %out, i64 %len
 store i8 42, ptr %addr
 %plus = add i64 %len, 1
 %next = add i64 %i, 1
 %more = icmp ne i64 %next, %n
 br i1 %more, label %head, label %exit
exit:
 ret void
}
"""


class Capacity(unittest.TestCase):
    def check(self, raw):
        plan = vec.discover_vec_push_loops(raw)
        self.assertEqual(plan["stats"]["proved"], 1, plan)
        site, = plan["sites"]
        self.assertEqual(site["proof"]["solver"], "both")
        self.assertEqual(site["proof"]["status"], "proved_unsat")
        self.assertEqual(site["guard"]["capacity"], "%cap")
        self.assertEqual(site["guard"]["initial"], "%initial")
        self.assertEqual(site["guard"]["count"], "%n")
        self.assertEqual((site["grow"], site["keep"]), ("cold", "write"))

    def test_grow_one(self):
        self.check(PUSH)

    def test_raw_vec_inner(self):
        self.check(PUSH.replace(b"RawVec_", b"RawVecInner_").replace(
            b"eq i64 %len, %cap", b"eq i64 %cap, %len").replace(b"ne i64 %next", b"ult i64 %next"))

    def test_cold_vec_push(self):
        self.check(PUSH.replace(b"@RawVec_grow_one", b'@"alloc::vec::Vec::push"'))

    def test_inverted(self):
        self.check(PUSH.replace(b"eq i64", b"ne i64").replace(
            b"%cold, label %write", b"%write, label %cold"))


class CapacityTraps(unittest.TestCase):
    def reject(self, raw, reason):
        plan = vec.discover_vec_push_loops(raw)
        self.assertEqual(plan["sites"], [])
        self.assertEqual(plan["stats"]["loops"], 1, plan)
        self.assertEqual(plan["diagnostics"][0]["reason"], reason)

    def test_double_push(self):
        self.reject(PUSH.replace(b"%len, 1", b"%len, 2"), "length_recurrence")

    def test_conditional_double_push(self):
        raw = PUSH.replace(b"%plus = add i64 %len, 1", b"""%a = add i64 %len, 1
 %b = add i64 %len, 2
 %plus = select i1 %go, i64 %a, i64 %b""")
        self.reject(raw, "length_recurrence")

    def test_two_grows(self):
        self.reject(PUSH.replace(b"cold:\n", b"cold:\n call void @RawVec_grow_one(ptr %vec)\n"),
                    "multiple_pushes")

    def test_non_dominating_cap(self):
        self.reject(PUSH.replace(b" %full =", b" %limit = load i64, ptr %vec\n %full =")
                    .replace(b"%len, %cap", b"%len, %limit"), "non_dominating_capacity")

    def test_aliased_mutator(self):
        raw = b"declare void @mutate(ptr)\n" + PUSH.replace(
            b"write:\n", b"write:\n call void @mutate(ptr %vec)\n")
        self.reject(raw, "possible_mutator")

    def test_wrapping_sum(self):
        raw = PUSH.replace(b"[%initial,", b"[-2,").replace(b"%len, %cap", b"%len, -1")
        self.reject(raw.replace(b"%next, %n", b"%next, 2"), "dead_capacity_guard")

    def test_underflow(self):
        self.reject(PUSH.replace(b"[%initial,", b"[8,").replace(b"%len, %cap", b"%len, 7"),
                    "dead_capacity_guard")

    def test_trip_off_by_one(self):
        self.reject(PUSH.replace(b"ne i64 %next", b"ule i64 %next"), "trip_count")

    def test_wrapping_trip(self):
        self.reject(PUSH.replace(b" %go =", b" %sum = add i64 %initial, %n\n %go =")
                    .replace(b"%next, %n", b"%next, %sum"), "unstable_guard")

    def test_side_effect(self):
        self.reject(PUSH.replace(b" %addr =", b" store i64 7, ptr %vec\n %addr ="),
                    "multiple_stores")


KERNELS = {
    "newline": ("u8", "s[i] == 10", [10]),
    "space": ("u8", "s[i] == 32", [32]),
    "multi": ("u8", "matches!(s[i], 34 | 92 | 10)", [34, 92, 10]),
    "ascii": ("u8", "s[i] >= 128", [128, 255]),
    "word32": ("u32", None, [0xdeadbeef]),
    "word64": ("u64", None, [0xdeadbeefbadc0ffe]),
}


def kernels():
    for name, (ty, expr, _) in KERNELS.items():
        args = f"s: &[{ty}]" + ("" if expr else f", target: {ty}")
        body = (f"for i in 0..s.len() {{ if {expr} {{return i}} }} s.len()" if expr else
                "s.iter().position(|&x| x == target).unwrap_or(s.len())")
        yield f"#[no_mangle] pub fn {name}({args}) -> usize {{ {body} }}"


class Mir(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.rs"
            path.write_text("\n".join(kernels()) + """
#[no_mangle] pub fn raw(p: *const u8, n: usize) -> usize {p as usize + n}
#[no_mangle] pub fn raw_mut(p: *mut u32, n: usize) -> usize {p as usize ^ n}
#[no_mangle] pub fn text(s: &str) -> usize {s.len()}
#[no_mangle] pub fn write(s: &mut [u16]) {s.fill(10)}
""")
            cls.mir, cls.ir = vec.compile_mir(path)
            cls.facts = vec.match_mir_slice_facts(cls.mir, cls.ir)

    def test_signatures(self):
        for name, (ty, _, _) in KERNELS.items():
            self.assertEqual(self.facts[name], [(0, 1, int(ty[1:]) // 8)])
        self.assertEqual(self.facts["text"], [(0, 1, 1)])
        self.assertEqual(self.facts["write"], [(0, 1, 2)])

    def test_raw_pointer_trap(self):
        self.assertFalse({"raw", "raw_mut"}.intersection(self.facts))

    def test_ambiguous_trap(self):
        extra = "\nfn other::word32(_1: *const u32, _2: usize) -> usize {\n"
        self.assertNotIn("word32", vec.match_mir_slice_facts(self.mir + extra, self.ir))

    def test_mismatched_type_trap(self):
        fake = self.mir.replace("&[u32]", "&[u8]")
        self.assertNotIn("word32", vec.match_mir_slice_facts(fake, self.ir))

    def test_missing_identity_trap(self):
        ir = self.ir.replace(b"#dbg_value(i64 %s.1,", b"#dbg_value(i64 poison,")
        self.assertNotIn("word32", vec.match_mir_slice_facts(self.mir, ir))

    def test_primitive_layout_trap(self):
        ir = self.ir.replace(b'DIBasicType(name: "u32", size: 32',
                             b'DIBasicType(name: "u32", size: 16')
        self.assertNotIn("word32", vec.match_mir_slice_facts(self.mir, ir))

    def test_layout_and_identity(self):
        for old, new in [
            (b'name: "length"', b'name: "capacity"'),
            (b'!DIBasicType(name: "u32"', b'!DIBasicType(name: "i32"'),
            (b'ptr noalias ', b'ptr '),
            (b'!DISubprogram(name: "word32",', b'!DISubprogram(name: "word32", linkageName: "other",'),
        ]:
            with self.subTest(old=old):
                self.assertIn(old, self.ir)
                self.assertNotIn("word32", vec.match_mir_slice_facts(
                    self.mir, self.ir.replace(old, new)))

    def test_duplicate_fragment(self):
        m = re.search(rb"^ +#dbg_value\(i64 %s.1, .*$", self.ir, re.M)
        data = self.ir.replace(m[0], m[0] + b"\n" + m[0])
        self.assertLess(len(vec.match_mir_slice_facts(self.mir, data)), len(self.facts))

    def test_no_vectorization_no_assume(self):
        manifest = vec.bind_mir_slice_manifest(SCAN, FACTS)
        out, plan = vec.apply_inline_vec(SCAN, mir_slices=manifest, passes="instcombine")
        self.assertEqual((out, plan["sites"]), (SCAN, []))

    def test_entry_reassignment(self):
        fake = re.sub(r"(^fn word32\(.*\n)", r"\1        _1 = copy _2;\n",
                      self.mir, flags=re.M)
        self.assertNotIn("word32", vec.match_mir_slice_facts(fake, self.ir))

    def test_independent_control_flow(self):
        # Leave even a valid transformation behind if the native definition
        # differs from the private one. Here all native symbols are missing.
        record = {}
        self.assertEqual(vec.live_inline_vec(SCAN, self.ir, self.mir, record), SCAN)
        self.assertGreater(record["assumes_proved_unsat"], 0)
        self.assertEqual(record["functions_vectorized"], 0)

    def test_local_lineage(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "local.rs"
            path.write_text("""
pub struct Holder<'a>{pub field: &'a [u8]}
impl Holder<'_> {
    #[inline(never)] pub fn find(&self) -> usize {
        let s = self.field;
        let mut i=0; while i<s.len() {if s[i]==95 {break} i+=1} i
    }
}""")
            mir, ir = vec.compile_mir(path)
        record = {}
        vec.live_inline_vec(SCAN, ir, mir, record)
        self.assertEqual(record["locals_matched"], 1)
        pattern = r"copy \(\(\*_1\)\.0: &\[u8\]\)"
        for rhs in ["copy _4 as &[u8] (Transmute)", "copy (*_2)", "copy _1"]:
            mutated = re.sub(pattern, rhs, mir)
            self.assertNotEqual(mir, mutated)
            vec.live_inline_vec(SCAN, ir, mutated, record)
            self.assertEqual(record["assumes_proved_unsat"], 0)

    def test_interim_is_not_a_loop(self):
        self.assertEqual(vec._vectors("vector.body:\nvector.body.interim:\n")[0], 1)

    def test_short_width(self):
        manifest = vec.bind_mir_slice_manifest(self.ir, self.facts)
        out, _ = vec.apply_inline_vec(self.ir, mir_slices=manifest, prefer_width=128)
        self.assertIn(b"load <16 x i8>", out)

    def test_real_vectorization(self):
        manifest = vec.bind_mir_slice_manifest(self.ir, self.facts)
        out, plan = vec.apply_inline_vec(self.ir, mir_slices=manifest)
        self.assertEqual({s["function"] for s in plan["sites"]}, set(KERNELS))
        for name, (ty, _, _) in KERNELS.items():
            pattern = rb"^define [^\n]+@" + name.encode() + rb"\(.*?^\}"
            body = re.search(pattern, out, re.M | re.S)[0]
            self.assertRegex(body, rb"load <\d+ x i" + ty[1:].encode() + rb">")


def _emit_object(ir, path):
    """Emit the already optimized module, with no extra IR transformation."""
    import ctypes as ct
    a, p = vec._api(), vec.llvm.P
    emit = a.LLVMTargetMachineEmitToMemoryBuffer
    emit.argtypes, emit.restype = [p, p, vec.llvm.U, p, p], vec.llvm.U
    a.LLVMGetBufferStart.argtypes, a.LLVMGetBufferStart.restype = [p], p
    a.LLVMGetBufferSize.argtypes, a.LLVMGetBufferSize.restype = [p], ct.c_size_t
    a.LLVMDisposeMemoryBuffer.argtypes, a.LLVMDisposeMemoryBuffer.restype = [p], None
    machine, error, buf = vec._host_machine(), p(), p()
    try:
        with vec.llvm.module(ir) as mod:
            if emit(machine, mod, 1, ct.byref(error), ct.byref(buf)):
                raise RuntimeError(vec._text(error).decode())
            path.write_bytes(ct.string_at(a.LLVMGetBufferStart(buf), a.LLVMGetBufferSize(buf)))
    finally:
        if buf:
            a.LLVMDisposeMemoryBuffer(buf)
        a.DisposeTargetMachine(machine)


# The Rust harness calls separately compiled, identical-ABI functions. A
# protected page on either side catches even a single out-of-range load.
HARNESS = r"""
use std::hint::black_box;
use std::time::Instant;
extern "C" {
    fn mmap(addr: usize, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
    fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
}
fn time<T>(f: impl Fn(&[T]) -> usize, s: &[T], reps: usize) -> u128 {
    let start = Instant::now();
    for _ in 0..reps { black_box(f(black_box(s))); }
    start.elapsed().as_nanos()
}
fn run<T: Copy + Default>(name: &str, hits: &[T], a: impl Fn(&[T]) -> usize,
                          b: impl Fn(&[T]) -> usize, bench: bool) {
    let size = std::mem::size_of::<T>();
    let page = unsafe {
        let mem = mmap(0, 12288, 0, 0x22, -1, 0);
        assert_ne!(mem as isize, -1);
        assert_eq!(mprotect(mem.add(4096), 4096, 3), 0);
        mem.add(4096)
    };
    let mut trials = 0;
    for n in (0..=130).chain([256/size, 4096/size]) {
        for off in [0,4096-n*size] {
            let s = unsafe { std::slice::from_raw_parts_mut(page.add(off).cast::<T>(), n) };
            s.fill(T::default());
            assert_eq!((a(s), b(s)), (n, n));
            trials += 1;
            for &hit in hits {
                for i in (0..n).rev() {
                    s[i] = hit; // all later positions also match
                    assert_eq!((a(s), b(s)), (i, i));
                    trials += 1;
                }
                s.fill(T::default());
            }
        }
    }
    println!("{} guard pairs {}", name, trials);
    if !bench {return}
    for bytes in [16,24,32,48,64,256,4096] {
        let n = bytes / size;
        let mut data = vec![T::default(); n];
        let reps = (4_000_000/bytes).max(5000);
        for pos in [n, n/2] {
            if pos < n {data[pos] = hits[0];}
            assert_eq!((a(&data),b(&data)),(pos,pos));
            let mut ratios = Vec::new();
            let mut native = Vec::new();
            let mut inline = Vec::new();
            for r in 0..22 {
                let (x,y) = if r%2 == 0 {
                    (time(&a,&data,reps),time(&b,&data,reps))
                } else {
                    let y = time(&b,&data,reps);
                    (time(&a,&data,reps),y)
                };
                if r != 0 {
                    ratios.push(x as f64/y as f64);
                    native.push(x); inline.push(y);
                }
            }
            ratios.sort_by(f64::total_cmp); native.sort(); inline.sort();
            println!("{} {} {} {:.3} {:.3} {:.3}x", name, bytes,
                     if pos==n {"miss"} else {"middle"}, native[10] as f64/reps as f64,
                     inline[10] as f64/reps as f64, ratios[10]);
        }
    }
}
"""


def native_benchmark(bench=True, prefer_width=None):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        rs, obj, opt = root / "scan.rs", root / "native.o", root / "opt.o"
        rs.write_text("\n".join(kernels()))
        mir, raw = vec.compile_mir(rs)
        facts = vec.match_mir_slice_facts(mir, raw)
        manifest = vec.bind_mir_slice_manifest(raw, facts)
        out, plan = vec.apply_inline_vec(raw, mir_slices=manifest, prefer_width=prefer_width)
        if len(plan["sites"]) != len(KERNELS):
            raise AssertionError(plan)
        harness = HARNESS + "\nfn main() {\n"
        for name, (ty, expr, hits) in KERNELS.items():
            pattern = rb"^define [^\n]+@" + name.encode() + rb"\(.*?^\}"
            for label, data in [("before", raw), ("after", out)]:
                body = re.search(pattern, data, re.M | re.S)[0]
                print(name, label, re.findall(rb"load <\d+ x i\d+>", body), flush=True)
            out = out.replace(b"@" + name.encode() + b"(", b"@opt_" + name.encode() + b"(")
            args = f"s: &[{ty}]" + ("" if expr else f", x: {ty}")
            params = "s" if expr else f"s, {hits[0]}"
            harness += f"""
    extern "Rust" {{fn {name}({args}) -> usize; fn opt_{name}({args}) -> usize;}}
    run("{name}", &{hits}, |s| unsafe {{ {name}({params}) }},
        |s| unsafe {{ opt_{name}({params}) }}, {str(bench).lower()});
"""
        _emit_object(out, opt)
        rustc = ["rustc", "--edition=2021", "-Copt-level=3", "-Ctarget-cpu=native",
                 "-Ccodegen-units=1"]
        subprocess.run(rustc + ["--crate-type=lib", "--emit=obj", str(rs), "-o", obj],
                       cwd=root, check=True)
        binary = root / "bench"
        subprocess.run(rustc + [f"-Clink-arg={obj}", f"-Clink-arg={opt}", "-", "-o", binary],
                       input=(harness + "}\n").encode(), cwd=root, check=True)
        subprocess.run(["taskset", "-c", "0", binary], cwd=root, check=True)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] in (["--benchmark"], ["--benchmark", "128"]):
        native_benchmark(prefer_width=128 if len(sys.argv) == 3 else None)
    else:
        unittest.main()

"""Run the proof even on loops that pare-ir would normally never suggest."""
import hashlib
import json
from pathlib import Path
import re
import tempfile
import subprocess
import unittest
from unittest.mock import patch

from tools import pare_loop_tv as tv
from tools.pare_tv import byte_class, egraph, transforms
from tools.pare_tv.byte_class import CLASS, NIBBLE
from tools.pare_tv.llvm import Function, Reject, module
from tools.pare_tv.prove import ASCII, CHECKED, COUNT, COUNT_LUT, DELIM, HAM, MAX, REV, SCAN, SEEDED, SUM, Validator


def compile_ir(src, unroll=1):
    # Keep scalar idioms visible. Other tests exercise stock -O without
    # disabling LLVM's cost model, including its remainder generation.
    flags = [] if unroll is None else [
        "-Cno-vectorize-loops", "-Cno-vectorize-slp", f"-Cllvm-args=-unroll-count={unroll}"]
    return subprocess.check_output(
        ["rustc", "--edition=2021", "--crate-type=lib", "-O", "--emit=llvm-ir",
         *flags, "-o", "-", "-"], input=src.encode())


def loops(fn):
    return [b for b in fn.blocks if len(fn.pred[b]) == 2
            and any(p not in fn.reachable(skip=b) for p in fn.pred[b])]


def model(raw, key, symbol="probe"):
    with module(raw) as mod:
        fn = Function(mod, symbol)
        head, = loops(fn)
        return Validator(fn, head, key).run()


def rust(body):
    return "#[no_mangle] pub unsafe fn probe" + body


def checked(key, swap=False):
    op, ty = key.split(":")[1].split("_")
    a, b = ("b", "a") if swap else ("a", "b")
    return rust(f"(a:*const {ty},b:*const {ty},dst:*mut {ty},n:usize)->usize{{"
                f"for i in 0..n{{match (*{a}.add(i)).checked_{op}(*{b}.add(i))"
                "{Some(x)=>*dst.add(i)=x,None=>return i}}n}")


def search(expr, count=1, split=False):
    params = "".join(f",d{i}:u8" for i in range(count))
    ret = ",out:*mut usize,j:usize)" if split else ")->usize"
    hit = "if i>j{*out=i;}return;" if split else "return i;"
    return rust(f"(a:*const u8,n:usize{params}{ret}{{"
                f"for i in 0..n{{let b=*a.add(i);if {expr}{{{hit}}}}}"
                + ("}" if split else "n}"))


def hamming(op="!=", ty="usize"):
    return rust(f"(a:*const u8,b:*const u8,n:usize,mut c:{ty})->{ty}{{"
                f"for i in 0..n{{c+=(*a.add(i){op}*b.add(i)) as {ty}}}c}}")


def scan(d, op="add"):
    return rust(f"(s:&mut[u8]){{for i in {d}..s.len(){{"
                f"s[i]=s[i].wrapping_{op}(s[i-{d}])}}}}")


def chunks(d, seed=0):
    rows = ",".join(f"v[{i}].wrapping_add(z[{i}])" for i in range(d))
    return rust(f"(s:&mut[u8]){{let mut z=[{seed}u8;{d}];for v in s.chunks_exact_mut({d}){{"
                f"let t=[{rows}];*<&mut [u8;{d}]>::try_from(v).unwrap()=t;z=t;}}}}")


def lut(mutate=False):
    table = list(range(256))
    for a, b in zip(b"ACGTRYMKBDHV", b"TGCAYRKMVHDB"):
        table[a] = b
        table[a+32] = b+32
    if mutate:
        table[ord("N")] = ord("X")
    return rust(f"(a:*const u8,d:*mut u8,n:usize){{static T:[u8;256]={table};"
                "for i in 0..n{*d.add(i)=T[*a.add(n-1-i) as usize]}}")


PREFIX = rust("(a:*mut u32,n:usize){let mut z=0u32;for i in 0..n{"
              "z=z.wrapping_add(*a.add(i));*a.add(i)=z;}}")
OUT_PREFIX = PREFIX.replace("a:*mut u32", "a:*const u32,d:*mut u32").replace("*a.add(i)=z", "*d.add(i)=z")
RAW = b"""
declare void @observe(i8)
define i64 @probe(ptr %p, i64 %n, i8 %d) {
entry:
  %empty = icmp eq i64 %n, 0
  br i1 %empty, label %exit, label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %step ]
  %at = getelementptr i8, ptr %p, i64 %i
  %v = load i8, ptr %at, align 1
  %test = icmp eq i8 %v, %d
  br i1 %test, label %exit, label %step
step:
  %next = add i64 %i, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop
exit:
  %ret = phi i64 [ 0, %entry ], [ %i, %loop ], [ %n, %step ]
  ret i64 %ret
}
"""
POINTER = b"""
define internal fastcc ptr @probe(ptr %p, i64 %n) {
entry:
  %end = getelementptr i8, ptr %p, i64 %n
  %empty = icmp eq i64 %n, 0
  br i1 %empty, label %miss, label %loop
loop:
  %cur = phi ptr [ %p, %entry ], [ %next, %step ]
  %v = load i8, ptr %cur, align 1
  %test = icmp slt i8 %v, 0
  br i1 %test, label %hit, label %step
step:
  %next = getelementptr i8, ptr %cur, i64 1
  %done = icmp eq ptr %next, %end
  br i1 %done, label %miss, label %loop
hit:
  ret ptr %cur
miss:
  %out = phi ptr [ %p, %entry ], [ %end, %step ]
  ret ptr %out
}
"""
CHECK = b"""
declare {i32, i1} @llvm.sadd.with.overflow.i32(i32, i32)
define i64 @probe(ptr %a, ptr %b, ptr %dst, i64 %n) {
entry:
  %empty = icmp eq i64 %n, 0
  br i1 %empty, label %miss, label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %step ]
  %pa = getelementptr i32, ptr %a, i64 %i
  %pb = getelementptr i32, ptr %b, i64 %i
  %pd = getelementptr i32, ptr %dst, i64 %i
  %x = load i32, ptr %pa
  %y = load i32, ptr %pb
  %t = call {i32, i1} @llvm.sadd.with.overflow.i32(i32 %x, i32 %y)
  %z = extractvalue {i32, i1} %t, 0
  %o = extractvalue {i32, i1} %t, 1
  br i1 %o, label %overflow, label %step
step:
  store i32 %z, ptr %pd
  %next = add i64 %i, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %miss, label %loop
overflow:
  ret i64 %i
miss:
  ret i64 %n
}
"""


def positives():
    for d in range(1, 5):
        expr = "b==d0" if d == 1 else "|".join(f"(b==d{i})" for i in range(d))
        for split in (False, True):
            yield f"delim{d}_{int(split)}", DELIM + str(d), search(expr, d, split)
        yield f"distance{d}", SCAN + str(d), scan(d)
        yield f"chunks{d}", SCAN + str(d), chunks(d)
    yield "non_ascii", ASCII, search("b>=128", 0)
    yield "non_ascii_split", ASCII, search("b>=128", 0, True)
    yield "position", DELIM+"1", rust("(s:&[u8])->usize{s.iter().position(|&b|b==32).unwrap_or(s.len())}")
    yield "hamming", HAM, hamming()
    yield "in_place", SUM, PREFIX
    yield "out_of_place", SUM, OUT_PREFIX
    yield "reverse", REV, lut()
    for cert in CHECKED:
        yield cert.split(":")[1], cert, checked(cert)
    for w in (32, 64):
        yield f"sum{w}", f"reduce:sum_u{w}_wrapping", rust(
            f"(a:*const u{w},n:usize,mut z:u{w})->u{w}{{"
            "for i in 0..n{z=z.wrapping_add(*a.add(i));}z}")
    yield "max", MAX, rust("(a:*const u32,n:usize,mut z:u32)->u32{for i in 0..n{z=z.max(*a.add(i))}z}")


def rust_traps():
    yield "wrong_threshold", ASCII, search("b>128", 0)
    yield "not_equal", DELIM+"1", search("b!=d0")
    yield "hamming_equal", HAM, hamming("==")
    yield "hamming_wrap", HAM, hamming(ty="u32")
    yield "subtract", SCAN+"1", scan(1, "sub")
    yield "wrong_stride", SCAN+"1", scan(2)
    yield "carry", SCAN+"3", chunks(3, 1)
    yield "unsigned", "checked:add_i32", checked("checked:add_u32")
    yield "swapped", "checked:sub_i32", checked("checked:sub_i32", True)
    yield "mutated_table", REV, lut(True)
    yield "reverse_direction", REV, lut().replace("n-1-i", "i")
    yield "reverse_write", REV, lut().replace("*d.add(i)", "*d.add(n-1-i)")
    yield "prefix_seed", SUM, PREFIX.replace("0u32", "1u32")
    yield "prefix_xor", SUM, PREFIX.replace("z.wrapping_add(*a.add(i))", "z ^ *a.add(i)")
    yield "prefix_shift", SUM, OUT_PREFIX.replace("*d.add(i)", "*d.add(i+1)")
    yield "volatile", ASCII, search("b>=128", 0).replace("*a.add(i)", "a.add(i).read_volatile()")
    yield "atomic", ASCII, search("b>=128", 0).replace(
        "*a.add(i)", "(*a.add(i).cast::<std::sync::atomic::AtomicU8>()).load(std::sync::atomic::Ordering::Relaxed)")
    yield "external_call", ASCII, search("b>=128", 0).replace(
        "if b", 'extern "C" {fn observe(v:u8);} observe(b);if b')


def ir_traps():
    key = DELIM + "1"
    for label, old, new in [
        ("off_by_one_bound", b"%done = icmp eq i64 %next, %n",
         b"%nm1 = sub i64 %n, 1\n  %done = icmp eq i64 %next, %nm1"),
        ("non_zero_start", b"phi i64 [ 0, %entry ], [ %next", b"phi i64 [ 1, %entry ], [ %next"),
        ("wrong_hit", b"%i, %loop", b"%bad, %loop"),
        ("zero_miss", b"[ %n, %step ]", b"[ 0, %step ]"),
        ("wrong_empty", b"%ret = phi i64 [ 0", b"%ret = phi i64 [ 42"),
        ("stride_two", b"add i64 %i, 1", b"add i64 %i, 2"),
        ("signed_length", b"eq i64 %next", b"sge i64 %next"),
        ("guard", b"eq i64 %n, 0", b"eq i64 %n, 1"),
        ("inverted_guard", b"eq i64 %n, 0", b"ne i64 %n, 0"),
        ("index_plus_one", b"ptr %p, i64 %i", b"ptr %p, i64 %bad"),
        ("vectorized", b"%test =", b"%wide = load <32 x i8>, ptr %at\n  %test ="),
        ("volatile_ir", b"load i8", b"load volatile i8"),
        ("atomic_ir", b"load i8, ptr %at,", b"load atomic i8, ptr %at monotonic,"),
        ("tiny", b"%next, %n", b"%next, 8"),
        ("poison", b"icmp eq i8 %v, %d", b"icmp eq i8 %v, poison"),
        ("unknown_call", b"%test =", b"call void @observe(i8 %v)\n  %test ="),
        ("inline_asm", b"%test =", b'call void asm sideeffect "", ""()\n  %test ='),
        ("fence", b"%test =", b"fence seq_cst\n  %test ="),
        ("side_effect", b"%test =", b"store i8 1, ptr %at\n  %test ="),
        ("division", b"%test =", b"%quot = udiv i8 %v, %d\n  %test ="),
        ("extra_phi", b"ret i64 %ret",
         b"%byte = phi i8 [0,%entry],[%v,%loop],[0,%step]\n  call void @observe(i8 %byte)\n  ret i64 %ret"),
        ("inverted_latch", b"eq i64 %next", b"ne i64 %next"),
        ("shift_trap", b"%test =", b"%bad_shift = shl i8 %v, %d\n  %test ="),
    ]:
        assert RAW.count(old) == 1, label
        ir = RAW.replace(old, new)
        if b"%bad," in ir or b"%bad\n" in ir:
            ir = ir.replace(b"%at =", b"%bad = add i64 %i, 1\n  %at =")
        yield label, key, ir

    yield "bridge_store", key, RAW.replace(
        b"%test, label %exit", b"%test, label %bridge").replace(
        b"exit:", b"bridge:\n  store i8 %v, ptr %at\n  br label %exit\nexit:").replace(
        b"[ %i, %loop ]", b"[ %i, %bridge ]")
    yield "dominated_escape", ASCII, POINTER.replace(
        b"ret ptr %cur", b"br label %later\nlater:\n  store i8 %v, ptr %p\n  ret ptr %cur")
    yield "pointer_stride", ASCII, POINTER.replace(b"%cur, i64 1", b"%cur, i64 2")
    yield "premature_store", "checked:add_i32", CHECK.replace(
        b"  store i32 %z, ptr %pd\n", b"").replace(b"  br i1 %o",
                                                b"  store i32 %z, ptr %pd\n  br i1 %o")
    yield "overflow_value", "checked:add_i32", CHECK.replace(b"store i32 %z", b"store i32 %y")
    yield "inverted_overflow", "checked:add_i32", CHECK.replace(
        b"label %overflow, label %step", b"label %step, label %overflow")


def composed_scan(raw, d):
    with module(raw) as mod:
        fn = Function(mod, "probe")
        candidates = [b for b in loops(fn) if sum(v.op == "store" for v in fn.blocks[b]) > d]
        head, = candidates
        return Validator(fn, head, SCAN+str(d)).run()


class TranslationTests(unittest.TestCase):
    def test_composed_scans(self):
        for d in (1, 2, 3):
            with self.subTest(stride=d):
                src = chunks(d) if d > 1 else rust(
                    "(s:&mut[u8]){s.iter_mut().reduce(|p,c|{*c=c.wrapping_add(*p);c});}")
                site = composed_scan(compile_ir(src, 4), d)
                self.assertEqual(site["chunks"], d)
                self.assertEqual(site["tv_proof"]["status"], "proved_unsat")
                self.assertEqual(site["tv_proof"]["unroll_factor"], 4)

    def test_trap_tail_arithmetic(self):
        raw = compile_ir(chunks(3), 4)
        bad, changed = re.subn(rb"(\S+\.epil = )add i8", rb"\1sub i8", raw, count=1)
        self.assertEqual(changed, 1)
        with self.assertRaisesRegex(Reject, "chunk_value"):
            composed_scan(bad, 3)

    def test_trap_tail_transfer(self):
        raw = compile_ir(chunks(2), 4)
        bad, changed = re.subn(rb"(\S+\.epil\.init = phi i8 .*?\], \[ )%[^,]+", rb"\g<1>0",
                               raw, count=1)
        self.assertEqual(changed, 1)
        with self.assertRaisesRegex(Reject, "chunk_transfer"):
            composed_scan(bad, 2)

    def test_trap_tail_count(self):
        raw = compile_ir(chunks(2), 4)
        bad, changed = re.subn(rb"(= and i64 %[^,]+, )3\n", rb"\g<1>1\n", raw, count=1)
        self.assertEqual(changed, 1)
        with self.assertRaisesRegex(Reject, "chunk_partition"):
            composed_scan(bad, 2)

    def test_trap_late_zero_miss(self):
        ir = CHECK.replace(b"ret i64 %n", b"ret i64 0")
        with self.assertRaisesRegex(Reject, "index_result"):
            model(ir, "checked:add_i32")

    def test_trap_tiny_dominating_guard(self):
        ir = RAW.replace(b"entry:", b"""origin:
  %small = icmp ult i64 %n, 16
  br i1 %small, label %entry, label %large
large:
  ret i64 %n
entry:""")
        with self.assertRaisesRegex(Reject, "tiny_trip_count"):
            model(ir, DELIM+"1")

    def test_malformed_scanner(self):
        with patch("subprocess.check_output", return_value=b'{"findings":"invalid"}'):
            sites, diag = tv.discover_tv(__file__, "unused")
        self.assertFalse(sites)
        self.assertEqual(diag["scanner_error"], "ValueError")

    def test_malformed_input(self):
        hint = dict(symbol="probe", block="loop", recommended_cert=DELIM+"1")
        sites, diag = tv.validate_candidates(RAW[:-3], [hint])
        self.assertFalse(sites)
        self.assertEqual(diag["reasons"], {"invalid_ir": 1})

    def test_private_fastcc(self):
        ir = compile_ir("""
            #[inline(never)] fn hidden(s:&[u8])->usize{
                s.iter().position(|&b|b>=128).unwrap_or(s.len())
            }
            #[no_mangle] pub fn outer(s:&[u8])->usize{hidden(s)}
        """, None)
        name, = re.findall(rb"define internal fastcc [^@\n]*@([^(]+)", ir)
        self.assertEqual(model(ir, ASCII, name.decode())["tv_proof"]["status"], "proved_unsat")

    def test_unrolled_checked(self):
        site = model(compile_ir(checked("checked:sub_i32"), None), "checked:sub_i32")
        self.assertEqual(site["tv_proof"]["unroll_factor"], 2)
        self.assertEqual(site["exit_mode"], "split_ult_len")

    def test_pointer_only_and_merged_return(self):
        site = model(POINTER, ASCII)
        self.assertEqual(site["early_incoming"], {"%cur": "$result_ptr"})
        self.assertEqual(site["normal_incoming"], {"%out": "$end_ptr"})
        self.assertEqual(site["base_ptr"], "%p")
        single = POINTER.replace(b"label %hit", b"label %miss").replace(
            b"hit:\n  ret ptr %cur\n", b"").replace(b"phi ptr [ %p, %entry ], [ %end",
                                                     b"phi ptr [ %cur, %loop ], [ %p, %entry ], [ %end")
        self.assertEqual(model(single, ASCII)["incoming"], {"%out": "$result_ptr"})

    def test_alias_guards(self):
        key = "checked:add_i32"
        pairs = [dict(a_ptr="%dst", b_ptr=x, len="%n", elem_bytes=4) for x in ("%a", "%b")]
        self.assertEqual(model(CHECK, key)["disjoint_pairs"], pairs)
        self.assertNotIn("disjoint_pairs", model(CHECK.replace(b"ptr %dst,", b"ptr noalias %dst,", 1), key))
        self.assertEqual(model(CHECK.replace(b"ptr %a,", b"ptr noalias %a,", 1), key)["disjoint_pairs"],
                         pairs[1:])

    def test_alpha_cache_and_changed_context(self):
        first = model(RAW, DELIM+"1")
        other = RAW.replace(b"%d", b"%renamed")
        with patch("z3.Solver.check", side_effect=AssertionError("cache miss")):
            second = model(other, DELIM+"1")
        self.assertEqual(first["tv_proof"], second["tv_proof"])
        self.assertEqual(second["args"][-1], "%renamed")
        with self.assertRaises(Reject):
            model(RAW.replace(b"[ %n, %step ]", b"[ 0, %step ]"), DELIM+"1")

    def test_non_ascii_variants(self):
        for body in (b"%test = icmp ugt i8 %v, 127", b"%test = icmp slt i8 %v, 0",
                     b"%high = and i8 %v, -128\n  %test = icmp ne i8 %high, 0"):
            fixture = RAW.replace(b"%test = icmp eq i8 %v, %d", body)
            self.assertEqual(model(fixture, ASCII)["tv_proof"]["status"], "proved_unsat")

    def test_plan_boundary(self):
        hint = dict(symbol="probe", block="loop", recommended_cert=DELIM+"1",
                    args=["%fake"], actionable=False, rewrite_spec={"threshold": 1})
        sites, diag = tv.validate_candidates(RAW, [hint, hint, None])
        self.assertEqual(diag["rejected"], 2)
        self.assertEqual(sites[0]["args"], ["%p", "%n", "%d"])
        self.assertEqual(sites[0]["incoming"], {"%ret": "$result"})
        self.assertEqual(tv.validate_candidates(RAW, [hint], set())[0], [])
        with patch.object(tv, "signatures", return_value={}):
            self.assertEqual(tv.validate_candidates(RAW, [hint], {DELIM+"1"})[0], [])
        with patch.object(tv, "signatures", return_value={DELIM+"1": (["usize"], "")}):
            self.assertEqual(tv.validate_candidates(RAW, [hint])[1]["reasons"], {"certificate_abi": 1})

    def test_solver_unknown(self):
        hint = dict(symbol="probe", block="loop", recommended_cert=DELIM+"1")
        self.assertFalse(tv.validate_candidates(RAW, [hint], timeout_ms=0)[0])
        from contextlib import ExitStack
        from tools.pare_tv import solver as tv_solver
        with ExitStack() as stack:
            stack.enter_context(patch("z3.Solver.check", return_value=tv.z3.unknown))
            stack.enter_context(patch.object(tv_solver, "_bitwuzla",
                                             return_value=tv_solver.Result(tv.z3.unknown, 1.0)))
            altered = RAW.replace(b"i8 %v, %d", b"i8 %v, 87")
            sites, diag = tv.validate_candidates(altered, [hint])
        self.assertFalse(sites)
        self.assertEqual(diag["reasons"], {"solver_unknown_or_timeout": 1})


def positive_test(key, src, name):
    def test(self):
        raw = compile_ir(src)
        site = model(raw, key)
        self.assertEqual(site["tv_proof"]["status"], "proved_unsat")
        # Even a successful proof must not cross an absent or incompatible ABI.
        hint = dict(symbol="probe", header_bb=site["header"], recommended_cert=key)
        sites, diag = tv.validate_candidates(raw, [hint])
        table = tv.signatures()
        if key not in table:
            self.assertEqual(diag["reasons"], {"missing_certificate": 1})
        elif name == "out_of_place" and len(table[key][0]) == 2:
            self.assertEqual(diag["reasons"], {"certificate_abi": 1})
        else:
            self.assertEqual(sites, [site])
        if name.startswith(("delim", "non_ascii")):
            split = name.endswith(("_1", "split"))
            self.assertEqual(site["exit_mode"], "split_ult_len" if split else "single")
        if key == HAM:
            self.assertIn("post_add", site)
        if name == "position":
            self.assertEqual(site["args"][-1], "const:i8:32")
        if name in ("out_of_place", "reverse"):
            self.assertEqual(len(site["disjoint_pairs"]), 1)
    return test


def trap_test(key, src):
    def test(self):
        raw = compile_ir(src) if isinstance(src, str) else src
        # Parsing, verification and loop identification must succeed. A
        # malformed fixture or a loop optimized away is not a negative test.
        with module(raw) as mod:
            fn = Function(mod, "probe")
            head, = loops(fn)
            with self.assertRaises(Reject):
                Validator(fn, head, key).run()
    return test


def unrolled_test(u):
    def test(self):
        raw = compile_ir(PREFIX.replace(",n:usize", "").replace("0..n", "0..128"), u)
        site = model(raw, SUM)
        self.assertEqual(site["tv_proof"]["unroll_factor"], u)
        self.assertEqual(site["args"][-1], "const:i64:128")
    return test


for label, cert, source in positives():
    setattr(TranslationTests, "test_positive_" + label, positive_test(cert, source, label))
for label, cert, source in (*rust_traps(), *ir_traps()):
    setattr(TranslationTests, "test_trap_" + label, trap_test(cert, source))
for factor in (2, 4, 8):
    setattr(TranslationTests, f"test_unrolled_{factor}", unrolled_test(factor))


def seeded(result=True, signed=False):
    ty = "i32" if signed else "u32"
    return rust(f"(a:*mut {ty},n:usize,mut z:{ty})" + ("->" + ty if result else "") +
                "{for i in 0..n{z=z.wrapping_add(*a.add(i));*a.add(i)=z;}" +
                ("z" if result else "") + "}")


def fixed(count, peeled):
    if peeled:
        return rust(f"(a:*mut u32){{for i in 1..{count}{{"
                    "*a.add(i)=(*a.add(i)).wrapping_add(*a.add(i-1));}}")
    return PREFIX.replace(",n:usize", "").replace("0..n", f"0..{count}")


SSE_SEARCH = rust("""
    (a:*const u8,n:usize)->usize {
        use core::arch::x86_64::*;
        let n=n&!15;
        let mut i=0;
        while i<n {
            let x=_mm_loadu_si128(a.add(i).cast());
            let m=_mm_movemask_epi8(x) as u16;
            if m!=0 { return i + m.trailing_zeros() as usize; }
            i+=16;
        }
        n
    }""")
SSE_HAM = rust("""
    (a:*const u8,b:*const u8,n:usize)->usize {
        use core::arch::x86_64::*;
        let n=n&!15;
        let mut i=0;
        let mut z=0;
        while i<n {
            let x=_mm_loadu_si128(a.add(i).cast());
            let y=_mm_loadu_si128(b.add(i).cast());
            let m=_mm_movemask_epi8(_mm_cmpeq_epi8(x,y)) as u16;
            z+=(!m).count_ones() as usize;
            i+=16;
        }
        z
    }""")
EMPTY = rust("(a:*const u8,n:usize,out:*mut usize)->usize{"
             "if n==0{*out=42;return 99;}for i in 0..n{if *a.add(i)>=128{return i;}}n}")
ORDERED = POINTER.replace(b"getelementptr ", b"getelementptr inbounds nuw ").replace(
    b"eq ptr %next, %end", b"uge ptr %next, %end")
CHAIN = RAW.replace(b"i8 %d)", b"i8 %d, i8 %a, i8 %b, i8 %c)").replace(
    b"br i1 %test, label %exit, label %step", b"""br i1 %test, label %exit, label %second
second:
  %two = icmp eq i8 %v, %a
  br i1 %two, label %exit, label %third
third:
  %three = icmp eq i8 %v, %b
  br i1 %three, label %exit, label %fourth
fourth:
  %four = icmp eq i8 %v, %c
  br i1 %four, label %exit, label %step""").replace(
    b"[ %i, %loop ]", b"[ %i, %loop ], [ %i, %second ], [ %i, %third ], [ %i, %fourth ]")
DIFFERENCE = RAW.replace(b"i64 %n,", b"i64 %end, i64 %start,", 1).replace(
    b"%empty =", b"%n = sub i64 %end, %start\n  %empty =")


SUFFIX = POINTER.replace(b"i64 %n)", b"i64 %n, i64 %s)").replace(
    b"entry:", b"""origin:
  %valid = icmp ule i64 %s, %n
  br i1 %valid, label %entry, label %skip
skip:
  ret ptr %p
entry:
  %slice = getelementptr inbounds nuw i8, ptr %p, i64 %s
  %len = sub i64 %n, %s""").replace(
    b"icmp eq i64 %n, 0", b"icmp eq i64 %n, %s").replace(b"[ %p, %entry ]", b"[ %slice, %entry ]")
DIAMOND = RAW.replace(b"%test = icmp eq i8 %v, %d", b"""%lo = icmp ult i8 %v, 42
  br i1 %lo, label %left, label %right
left:
  %x = icmp eq i8 %v, %d
  br label %join
right:
  %y = icmp eq i8 %d, %v
  br label %join
join:
  %test = phi i1 [ %x, %left ], [ %y, %right ]""").replace(b"[ %i, %loop ]", b"[ %i, %join ]")
ADJACENT = RAW.replace(b"i64 %n, i8 %d", b"i64 %n").replace(
    b"eq i64 %n, 0", b"ule i64 %n, 1").replace(
    b"[ 0, %entry ], [ %next", b"[ 1, %entry ], [ %next").replace(
    b"getelementptr i8", b"getelementptr i32").replace(
    b"""%v = load i8, ptr %at, align 1
  %test = icmp eq i8 %v, %d
  br i1 %test, label %exit, label %step""", b"""%v = load i32, ptr %at
  %prev = getelementptr i32, ptr %at, i64 -1
  %x = load i32, ptr %prev
  %sum = add i32 %v, %x
  store i32 %sum, ptr %at
  br label %step""").replace(
    b"%ret = phi i64 [ 0, %entry ], [ %i, %loop ], [ %n, %step ]\n  ret i64 %ret",
    b"ret i64 0")


def reduction_ir():
    # The optimizer normally combines a vector sum of zero-extended flags
    # into a mask popcount. Exercise the equivalent unreduced IR as well.
    raw = compile_ir(SSE_HAM)
    raw, count = re.subn(
        rb"  %\S+ = bitcast <16 x i1> (%\S+) to i16\n.*?  (%\S+) = zext [^\n]+ to i64",
        rb"  %lanes = zext <16 x i1> \1 to <16 x i8>\n"
        rb"  %count = call i8 @llvm.vector.reduce.add.v16i8(<16 x i8> %lanes)\n"
        rb"  \2 = zext i8 %count to i64", raw, flags=re.S)
    assert count == 1
    return raw + b"\ndeclare i8 @llvm.vector.reduce.add.v16i8(<16 x i8>)\n"


def more_positives():
    yield "seed_result", SEEDED, seeded(), 1
    yield "seed_signed", SEEDED, seeded(signed=True), 1
    yield "seed_unused", SEEDED, seeded(False), 1
    for n, factor in ((256, 2), (65536, 4), (257, 8), (65537, 8)):
        yield f"fixed_{n}", SUM, fixed(n, n % 2), factor
    yield "match_four", DELIM+"4", rust(
        "(p:*const u8,n:usize)->usize{let mut i=0;while i<n{"
        "match *p.add(i){3|21|65|213=>return i,_=>{}}i+=1;}n}"), 1
    yield "empty_handler", ASCII, EMPTY, 1
    yield "pointer_order", ASCII, rust(
        "(a:*const u8,n:usize)->usize{let end=a.add(n);let mut p=a;"
        "while p<end{if *p>127{return p.offset_from_unsigned(a);}p=p.add(1);}n}"), 1
    yield "difference", ASCII, rust(
        "(a:*const u8,end:usize,s:usize)->usize{if s>=end{return 0;}let n=end-s;"
        "for i in 0..n{if *a.add(i)>=128{return i;}}n}"), 1
    yield "mask", DELIM+"1", search("b==d0").replace("for i", "let n=n&!7;for i"), 1
    yield "sse_ascii", ASCII, SSE_SEARCH, 1
    yield "sse_hamming", HAM, SSE_HAM, 1
    yield "vector_rgba", SCAN+"4", chunks(4), None


def fixture_function(mod, raw):
    symbol, = re.findall(rb"^define [^@\n]*@([^(]+)", raw, re.M)
    return Function(mod, symbol.decode())


def vector_main(raw):
    with module(raw) as m:
        fn = fixture_function(m, raw)
        head, = [b for b in loops(fn) if sum(v.op == "store" for v in fn.blocks[b]) > 1]
        return Validator(fn, head, SCAN+"4").run()


def extra_positive(key, src, factor, label):
    def test(self):
        raw = compile_ir(src, factor)
        site = vector_main(raw) if factor is None else model(raw, key)
        self.assertEqual(site["tv_proof"]["status"], "proved_unsat")
        if key == SEEDED:
            self.assertEqual(tv.expected_abi(site), (["*mut u32", "usize", "u32"], "u32"))
            self.assertEqual(len(site["args"]), 3)
            self.assertEqual("$result" in site["incoming"].values(), label != "seed_unused")
            hint = dict(symbol=site["function"], block=site["header"], recommended_cert=SUM)
            with patch.object(tv, "signatures", return_value={SEEDED: tv.expected_abi(site)}):
                self.assertEqual(tv.validate_candidates(raw, [hint])[0], [site])
            with patch.object(tv, "signatures", return_value={SEEDED: (["usize"], "")}):
                self.assertEqual(tv.validate_candidates(raw, [hint])[1]["reasons"],
                                 {"certificate_abi": 1})
        if label.startswith("fixed_"):
            self.assertEqual(site["args"][1], "const:i64:" + label.split("_")[1])
            self.assertEqual(site["tv_proof"]["unroll_factor"], factor)
        if label.startswith("sse_"):
            self.assertIn(b"load <16 x i8>", raw)
            self.assertEqual(site["tv_proof"]["unroll_factor"], 16)
        if label == "vector_rgba":
            self.assertIn(b"add <4 x i8>", raw)
            self.assertEqual(site["chunks"], 4)
        if label == "pointer_order":
            self.assertIn(b"icmp ult ptr", raw)
        if label == "match_four":
            self.assertIn(b"switch i8", raw)
        if label == "empty_handler":
            self.assertIn(b"store i64 42", raw)
    return test


def extra_traps():
    yield "empty_skips_one", ASCII, EMPTY.replace("n==0", "n<=1")
    yield "ordered_roots", ASCII, ORDERED.replace(
        b"ptr %p, i64 %n)", b"ptr %p, i64 %n, ptr %q)").replace(
        b"ptr %p, i64 %n\n", b"ptr %q, i64 %n\n")
    yield "ordered_wrap", ASCII, ORDERED.replace(b"inbounds nuw ", b"", 1)
    yield "ordered_no_nuw", ASCII, ORDERED.replace(b"inbounds nuw ", b"inbounds ")
    yield "ordered_no_inbounds", ASCII, ORDERED.replace(b"inbounds nuw ", b"nuw ")
    yield "seed_offset", SEEDED, seeded().replace("for i", "z=z.wrapping_add(1);for i")
    yield "seed_subtract", SEEDED, seeded().replace("wrapping_add", "wrapping_sub")
    yield "seed_stale", SEEDED, seeded().replace("*a.add(i)=z;", "*a.add(i)=z.wrapping_sub(1);")
    yield "chain_byte", DELIM+"4", CHAIN.replace(
        b"%three = icmp eq i8 %v, %b", b"%other = xor i8 %v, 1\n  %three = icmp eq i8 %other, %b")
    yield "chain_inverted", DELIM+"4", CHAIN.replace(b"eq i8 %v, %b", b"ne i8 %v, %b")
    yield "chain_store", DELIM+"4", CHAIN.replace(b"third:", b"third:\n  store i8 %v, ptr %p")
    yield "chain_escape", DELIM+"4", CHAIN.replace(
        b"[ %i, %third ]", b"[ %bad, %third ]").replace(b"third:", b"third:\n  %bad = add i64 %i, 1")
    observer, = re.findall(rb"declare void (@\w+)", CHAIN)
    yield "chain_call", DELIM+"4", CHAIN.replace(
        b"third:", b"third:\n  call void " + observer + b"(i8 %v)")
    yield "diamond_path", DELIM+"1", DIAMOND.replace(b"eq i8 %d, %v", b"ne i8 %d, %v")
    yield "suffix_wrap", ASCII, SUFFIX.replace(b"ule i64 %s, %n", b"uge i64 %s, %n")
    yield "suffix_wrong_length", ASCII, SUFFIX.replace(b"%len = sub", b"%len = add")
    yield "wrong_previous", SUM, ADJACENT.replace(b"ptr %at, i64 -1", b"ptr %at, i64 -2")
    yield "length_underflow", DELIM+"1", DIFFERENCE
    yield "masked_underflow", DELIM+"1", DIFFERENCE.replace(
        b"%n = sub i64 %end, %start", b"%delta = sub i64 %end, %start\n  %n = and i64 %delta, -8")
    yield "escaping_hit_flag", DELIM+"1", RAW.replace(
        b"label %exit, label %loop", b"label %empty_path, label %loop", 1).replace(
        b"exit:", b"empty_path:\n  ret i64 0\nexit:").replace(
        b"[ 0, %entry ], [ %i", b"[ %i").replace(
        b"ret i64 %ret", b"br label %later\nlater:\n  %x = select i1 %test, i64 %ret, i64 3\n  ret i64 %x")
    yield "ascii_lane", ASCII, SSE_SEARCH.replace("if m!=0", "let m=m&!128;if m!=0")
    yield "ascii_no_offset", ASCII, SSE_SEARCH.replace("i + m.trailing_zeros() as usize", "i")
    yield "hamming_lane", HAM, SSE_HAM.replace("(!m)", "(!m & !32)")
    yield "hamming_equal_lanes", HAM, SSE_HAM.replace("(!m)", "m")


class GeneralTests(unittest.TestCase):
    def test_diamond(self):
        self.assertEqual(model(DIAMOND, DELIM+"1")["args"][-1], "%d")

    def test_suffix(self):
        self.assertEqual(model(SUFFIX, ASCII)["args"], ["%slice", "%len"])

    def test_previous_element(self):
        self.assertEqual(model(ADJACENT, SUM)["args"], ["%p", "%n"])

    def test_vector_bitwise(self):
        raw = compile_ir(SSE_SEARCH)
        # Force the low bits to one while preserving each sign bit.
        raw, count = re.subn(
            rb"(%\S+) = icmp slt <16 x i8> (%\S+), zeroinitializer",
            rb"%high = and <16 x i8> \2, splat (i8 -128)\n"
            rb"  %low = xor <16 x i8> \2, splat (i8 127)\n"
            rb"  %both = or <16 x i8> \2, %low\n"
            rb"  %combined = or <16 x i8> %high, %both\n"
            rb"  \1 = icmp slt <16 x i8> %combined, zeroinitializer", raw)
        self.assertEqual(count, 1)
        self.assertEqual(model(raw, ASCII)["tv_proof"]["status"], "proved_unsat")

    def test_vector_reduce(self):
        self.assertEqual(model(reduction_ir(), HAM)["tv_proof"]["status"], "proved_unsat")

    def test_trap_reduce_wrong_predicate(self):
        raw = reduction_ir().replace(b"icmp ne <16 x i8>", b"icmp eq <16 x i8>")
        with self.assertRaisesRegex(Reject, "reduction_step|reduction_result"):
            model(raw, HAM)

    def test_chain(self):
        self.assertEqual(model(CHAIN, DELIM+"4")["args"][2:], ["%d", "%a", "%b", "%c"])

    def test_order_predicates(self):
        for condition, swap in [(b"uge ptr %next, %end", False), (b"ule ptr %end, %next", False),
                                (b"ult ptr %next, %end", True), (b"ugt ptr %end, %next", True)]:
            raw = ORDERED.replace(b"uge ptr %next, %end", condition)
            if swap:
                raw = raw.replace(b"%done, label %miss, label %loop",
                                  b"%done, label %loop, label %miss")
            self.assertEqual(model(raw, ASCII)["tv_proof"]["status"], "proved_unsat")

    def test_guarded_pointer_difference(self):
        raw = DIFFERENCE.replace(b"i64 %end, i64 %start,", b"ptr %q,").replace(
            b"%n = sub", b"%end = ptrtoint ptr %q to i64\n  %start = ptrtoint ptr %p to i64\n  %n = sub"
        ).replace(b"eq i64 %n, 0", b"ule i64 %end, %start")
        self.assertEqual(model(raw, DELIM+"1")["args"][1], "%n")

    def test_trap_inner_cycle(self):
        raw = CHAIN.replace(b"third:", b"""third:
  %repeat = icmp eq i8 %v, 23
  br i1 %repeat, label %third, label %nextcheck
nextcheck:""").replace(b"[ %i, %third ]", b"[ %i, %nextcheck ]")
        with module(raw) as m:
            fn = fixture_function(m, raw)
            with self.assertRaisesRegex(Reject, "loop_cfg"):
                Validator(fn, "loop", DELIM+"4").run()

    def test_trap_off_by_one_peeled(self):
        raw = compile_ir(fixed(257, True), 4)
        bad, count = re.subn(rb"(icmp eq i64 [^,]+, )257", rb"\g<1>256", raw)
        self.assertEqual(count, 1)
        with self.assertRaisesRegex(Reject, "partial_unroll"):
            model(bad, SUM)

    def test_trap_seed_wrong_result(self):
        raw = compile_ir(seeded())
        carry, = re.findall(rb"  (%\S+) = phi i32 .*?%start \]\n", raw)
        bad, count = re.subn(rb"(phi i32 \[ %\S+, %start \], \[ )%\S+,", rb"\g<1>" + carry + b",", raw)
        self.assertEqual(count, 1)
        with self.assertRaisesRegex(Reject, "reduction_result"):
            model(bad, SEEDED)

    def test_trap_seed_store_order(self):
        raw = compile_ir(seeded().replace(",n:usize", "").replace("0..n", "0..256"), 4)
        self.assertEqual(model(raw, SEEDED)["tv_proof"]["unroll_factor"], 4)
        stores = re.findall(rb"  store i32 [^\n]+", raw)
        self.assertEqual(len(stores), 4)
        bad = raw.replace(stores[0], b"").replace(stores[1], stores[1]+b"\n"+stores[0])
        with self.assertRaises(Reject):
            model(bad, SEEDED)

    def test_trap_wide_vector(self):
        raw = RAW.replace(b"%test =", b"%wide = load <32 x i8>, ptr %at\n  %test =")
        with self.assertRaisesRegex(Reject, "wide_vector"):
            model(raw, DELIM+"1")

    def test_trap_rgba_prologue(self):
        raw = compile_ir(chunks(4), None)
        bad = raw.replace(b"add <4 x i8>", b"xor <4 x i8>", 1)
        with self.assertRaisesRegex(Reject, "chunk_value"):
            vector_main(bad)

    def test_trap_rgba_transfer(self):
        raw = compile_ir(chunks(4), None)
        bad, count = re.subn(rb"(phi <4 x i8> \[ zeroinitializer, [^]]+\], \[ )%[^,]+",
                             rb"\g<1>zeroinitializer", raw)
        self.assertEqual(count, 1)
        with self.assertRaisesRegex(Reject, "chunk_transfer"):
            vector_main(bad)


for label, cert, source, factor in more_positives():
    setattr(GeneralTests, "test_positive_" + label, extra_positive(cert, source, factor, label))
for label, cert, source in extra_traps():
    setattr(GeneralTests, "test_trap_" + label, trap_test(cert, source))


def table_search(values, guard=""):
    return rust(f"(a:*const u8,n:usize)->usize{{static T:[u8;{len(values)}]={values};"
                f"for i in 0..n{{let b=*a.add(i);if {guard}T[b as usize]!=0{{return i;}}}}n}}")


def class_members(site):
    lut = bytes.fromhex(site["args"][-1].removeprefix("const_bytes:"))
    assert len(lut) == (32 if site["cert"] in (NIBBLE, COUNT_LUT) else 64)
    return [b for b in range(256) if any(lut[j+(b & 15)] & lut[j+16+(b >> 4)]
                                         for j in range(0, len(lut), 32))]


def packed(size, shift=4):
    """A parallel prefix within a vector, with a previous four-byte pixel."""
    ty = f"<{size} x i8>"

    def shuffle(value, mask, source):
        indices = ", ".join(f"i32 {i}" for i in mask)
        return (f"shufflevector {source} {value}, {source} zeroinitializer, "
                f"<{size} x i32> <{indices}>")

    lines = [f"  %carry = {shuffle('%prev', [i % 4 for i in range(size)], '<4 x i8>')}"]
    last = "%data"
    for offset in range(shift, size, 4):
        mask = [size] * offset + list(range(size-offset))
        lines.append(f"  %s{offset} = {shuffle('%data', mask, ty)}")
        lines.append(f"  %a{offset} = add {ty} {last}, %s{offset}")
        last = f"%a{offset}"
    body = "\n".join(lines)
    return f"""
define void @probe(ptr %p, i64 %len) {{
entry:
  %bulk = and i64 %len, -{size}
  %n = add i64 %bulk, 4
  %empty = icmp eq i64 %bulk, 0
  br i1 %empty, label %exit, label %loop
loop:
  %i = phi i64 [4, %entry], [%next, %loop]
  %out = getelementptr i8, ptr %p, i64 %i
  %back = getelementptr i8, ptr %out, i64 -4
  %prev = load <4 x i8>, ptr %back, align 1
  %data = load {ty}, ptr %out, align 1
{body}
  %sum = add {ty} %carry, {last}
  store {ty} %sum, ptr %out, align 1
  %next = add i64 %i, {size}
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}}
""".encode()


TABLE = [int(32 <= i < 127 and i not in b"()<>@,;:") for i in range(256)]
TWELVE = [int(i % 16 == (i // 16) % 12) for i in range(256)]
CURSOR = rust("(a:*const u8,n:usize,pos:usize,p:*mut *const u8,l:*mut usize)->usize{"
              "if pos>=n{return n;}*p=a.add(pos);*l=n-pos;"
              "for i in pos..n{if *a.add(i)==32{return i;}}n}")
END = POINTER.replace(b"i64 %n)", b"ptr %end)").replace(
    b"%end = getelementptr i8, ptr %p, i64 %n", b"""%a = ptrtoint ptr %p to i64
  %b = ptrtoint ptr %end to i64
  %n = sub i64 %b, %a""").replace(b"eq i64 %n, 0", b"uge ptr %p, %end")
OFFSET = RAW.replace(b"i64 %n,", b"i64 %pos, i64 %n,", 1).replace(
    b"%empty = icmp eq i64 %n, 0", b"""%slice = getelementptr i8, ptr %p, i64 %pos
  %size = sub i64 %n, %pos
  %empty = icmp uge i64 %pos, %n""").replace(
    b"[ 0, %entry ]", b"[ %pos, %entry ]")
FLAG = RAW.replace(b"%test = icmp eq i8 %v, %d", b"""%cr = icmp eq i8 %v, 13
  %lf = icmp eq i8 %v, 10
  %test = or i1 %cr, %lf""").replace(
    b"ret i64 %ret", b"""%ok = phi i1 [ false, %entry ], [ %test, %loop ], [ %test, %step ]
  %out = select i1 %ok, i64 %ret, i64 %n
  ret i64 %out""")
LOOKUP = b'@t = private constant [128 x i8] c"' + bytes(65 + x for x in TABLE[:128]) + b'"\n'
BOUNDED = LOOKUP + RAW.replace(b"%test = icmp eq i8 %v, %d", b"""%hi = icmp uge i8 %v, 128
  br i1 %hi, label %exit, label %lookup
lookup:
  %idx = zext i8 %v to i64
  %ptr = getelementptr [128 x i8], ptr @t, i64 0, i64 %idx
  %byte = load i8, ptr %ptr
  %test = icmp eq i8 %byte, 65""").replace(
    b"[ %i, %loop ]", b"[ %i, %loop ], [ %i, %lookup ]")


def universal_traps():
    yield "hidden_input", NIBBLE, search("(b ^ d0) < 33")
    yield "conditional_write", NIBBLE, BOUNDED.replace(
        b"lookup:", b"lookup:\n  store i8 1, ptr %at")
    yield "table_panic", NIBBLE, BOUNDED.replace(b"%hi, label %exit", b"%hi, label %panic").replace(
        b"[ %i, %loop ], ", b"").replace(b"lookup:", b"panic:\n  unreachable\nlookup:")
    yield "table_unchecked", NIBBLE, BOUNDED.replace(b"uge i8 %v, 128", b"ugt i8 %v, 128")
    yield "table_signed_index", NIBBLE, BOUNDED.replace(b"zext i8 %v", b"sext i8 %v").replace(
        b"uge i8 %v, 128", b"eq i8 %v, 128")
    yield "table_index_offset", NIBBLE, BOUNDED.replace(
        b"%ptr =", b"%off = add i64 %idx, 1\n  %ptr =").replace(b"i64 %idx\n", b"i64 %off\n")
    yield "table_mutable", NIBBLE, BOUNDED.replace(b"private constant", b"private global")
    yield "table_external_init", NIBBLE, BOUNDED.replace(
        b"private constant", b"private externally_initialized constant")
    yield "table_interposed", NIBBLE, BOUNDED.replace(b"private constant", b"weak constant")
    yield "table_volatile", NIBBLE, BOUNDED.replace(b"%byte = load", b"%byte = load volatile")
    yield "table_input", NIBBLE, BOUNDED.replace(b"i8 %byte, 65", b"i8 %byte, %d")
    yield "all_bytes", NIBBLE, RAW.replace(b"eq i8 %v, %d", b"ule i8 %v, 255")
    yield "no_bytes", NIBBLE, RAW.replace(b"eq i8 %v, %d", b"ult i8 %v, 0")
    yield "high_hit_density_skip_spaces", NIBBLE, RAW.replace(b"eq i8 %v, %d", b"ne i8 %v, 32")
    yield "runtime_shift", NIBBLE, RAW.replace(b"%test = icmp eq i8 %v, %d",
        b"%bit = lshr i8 23, %v\n  %test = icmp ne i8 %bit, 0")
    yield "flag_depends_on_byte", DELIM+"2", FLAG.replace(b"%test, %loop", b"%cr, %loop")
    yield "flag_depends_on_input", DELIM+"2", FLAG.replace(
        b"%cr =", b"%dynamic = icmp eq i8 %v, %d\n  %cr =").replace(b"%test, %step", b"%dynamic, %step")
    yield "unguarded_cursor", DELIM+"1", OFFSET.replace(b"uge i64 %pos", b"eq i64 %pos")
    yield "relative_cursor", DELIM+"1", OFFSET.replace(
        b"%at =", b"%rel = sub i64 %i, %pos\n  %at =").replace(b"%i, %loop", b"%rel, %loop")
    yield "missing_subptr", DELIM+"1", OFFSET.replace(b"ptr %p, i64 %pos\n", b"ptr %p, i64 1\n")
    yield "late_subptr", DELIM+"1", OFFSET.replace(
        b"  %slice = getelementptr i8, ptr %p, i64 %pos\n", b"").replace(
        b"  %at =", b"  %slice = getelementptr i8, ptr %p, i64 %pos\n  %at =")
    yield "wrong_sublen", DELIM+"1", OFFSET.replace(b"sub i64 %n, %pos", b"sub i64 %pos, %n")
    yield "ptr_underflow", ASCII, END.replace(b"uge ptr", b"eq ptr")
    yield "ptr_reversed", ASCII, END.replace(b"sub i64 %b, %a", b"sub i64 %a, %b")
    yield "ptr_signed", ASCII, END.replace(b"uge ptr", b"sge ptr")
    yield "packed_sub", SCAN+"4", packed(8).replace(b"add <8 x i8>", b"sub <8 x i8>")
    yield "packed_distance", SCAN+"4", packed(16, 3)
    yield "packed_saturate", SCAN+"4", packed(8).replace(
        b"%sum = add <8 x i8> %carry, %a4",
        b"%sum = call <8 x i8> @llvm.uadd.sat.v8i8(<8 x i8> %carry, <8 x i8> %a4)"
    ) + b"\ndeclare <8 x i8> @llvm.uadd.sat.v8i8(<8 x i8>, <8 x i8>)\n"
    yield "packed_seed", SCAN+"4", packed(8).replace(b"%out, i64 -4", b"%out, i64 -3")
    yield "packed_high_lane", SCAN+"4", packed(16).replace(b"i32 11>", b"i32 10>", 1)
    yield "packed_wide", SCAN+"4", packed(32)
    yield "packed_bad_latch", SCAN+"4", packed(8).replace(b"%i, 8", b"%i, 4")
    yield "chunk_shifted", SCAN+"2", chunks(2).replace("z=t;", "z=[t[1],t[0]];")
    yield "chunk_wrong_carry", SCAN+"4", chunks(4, 9)


class UniversalTests(unittest.TestCase):
    def test_table_single_bit(self):
        changed = TABLE.copy()
        changed[200] ^= 1
        raw = compile_ir(table_search(changed))
        self.assertEqual(class_members(model(raw, NIBBLE)), [i for i, x in enumerate(changed) if x])
        wrong = byte_class.synthesize([i for i, x in enumerate(TABLE) if x])
        with patch.object(byte_class, "synthesize", return_value=wrong):
            with self.assertRaisesRegex(Reject, "byte_class_mismatch|search_predicate"):
                model(raw, NIBBLE)

    def test_trap_second_plane(self):
        wrong = bytearray(byte_class.synthesize([i for i, x in enumerate(TWELVE) if x]))
        wrong[48+11] = 0
        with patch.object(byte_class, "synthesize", return_value=bytes(wrong)):
            with self.assertRaisesRegex(Reject, "byte_class_mismatch|search_predicate"):
                model(compile_ir(table_search(TWELVE)), CLASS)

    def test_classifier_catalog_and_discovery(self):
        raw = compile_ir(table_search(TWELVE))
        hints = list(tv.byte_candidates(raw, []))
        self.assertEqual(len(hints), 1)
        with patch.object(tv, "signatures", return_value={}):
            self.assertEqual(tv.validate_candidates(raw, hints)[1]["reasons"], {"missing_certificate": 1})
        with patch.object(tv, "signatures", return_value={
                CLASS: (["*const u8", "usize", "*const u8"], "usize")}):
            sites, diag = tv.validate_candidates(raw, hints)
            self.assertEqual(diag["proved_unsat"], 1)
            self.assertEqual(sites[0]["cert"], CLASS)

    def test_bounded_array_gep(self):
        self.assertEqual(class_members(model(BOUNDED, NIBBLE)),
                         [i for i in range(256) if i >= 128 or not TABLE[i]])

    def test_explicit_pointer_end(self):
        self.assertEqual(model(END, ASCII)["args"], ["%p", "%n"])

    def test_shared_hit_bridge_flag(self):
        raw = RAW.replace(b"label %exit, label %loop", b"label %empty_path, label %loop", 1)
        raw = raw.replace(b"label %exit, label %step", b"label %hit, label %step")
        raw = raw.replace(b"exit:", b"""empty_path:
  ret i64 0
hit:
  %suffix = getelementptr i8, ptr %p, i64 %i
  br label %exit
exit:
  %rest = phi ptr [ %p, %step ], [ %suffix, %hit ]""")
        raw = raw.replace(b"[ 0, %entry ], [ %i, %loop ]", b"[ %i, %hit ]")
        raw = raw.replace(b"ret i64 %ret", b"""br label %use
use:
  %flag = phi i1 [ %test, %exit ]
  %out = select i1 %flag, i64 %ret, i64 %n
  ret i64 %out""")
        site = model(raw, DELIM+"1")
        self.assertEqual(site["normal_incoming"]["%test"], "$found")
        self.assertEqual(site["early_incoming"]["%test"], "$found")

    def test_suffix_pointer_guard(self):
        raw = SUFFIX[SUFFIX.index(b"define"):]
        raw = raw[:raw.index(b"origin:")] + raw[raw.index(b"entry:"):]
        raw = raw.replace(b"getelementptr i8", b"getelementptr inbounds nuw i8")
        raw = raw.replace(b"eq i64 %n, %s", b"uge ptr %slice, %end")
        self.assertEqual(model(raw, ASCII)["args"], ["%slice", "%len"])

    def test_trap_folded_tail_store(self):
        raw = compile_ir(chunks(3), 2)
        bad, n = re.subn(rb"(\S+\.epil = )add i8", rb"\1sub i8", raw, count=1)
        self.assertEqual(n, 1)
        with self.assertRaisesRegex(Reject, "chunk_value"):
            composed_scan(bad, 3)

    def test_trap_peeled_tail_cursor(self):
        raw = compile_ir(scan(3), 4)
        bad, n = re.subn(rb"(\.epil\.init = phi i64 .*?\], \[ )%[^,]+", rb"\g<1>3",
                         raw, count=1)
        self.assertEqual(n, 1)
        with self.assertRaisesRegex(Reject, "chunk_transfer"):
            composed_scan(bad, 3)

    def test_guarded_cursor(self):
        site = model(OFFSET, DELIM+"1")
        self.assertEqual(site["args"], ["%slice", "%size", "%d"])
        self.assertEqual(site["post_add"], "%pos")

    def test_multi_delimiter_flag(self):
        self.assertEqual(model(FLAG, DELIM+"2")["incoming"]["%ok"], "$found")

    def test_packed_lanes(self):
        for size in (8, 16):
            with self.subTest(size=size):
                self.assertEqual(model(packed(size), SCAN+"4")["tv_proof"]["unroll_factor"], size//4)

    def test_long_local_names(self):
        prefix = b"%" + b"a"*1025
        raw = RAW.replace(b"%next", prefix+b"1").replace(b"%test", prefix+b"2")
        self.assertEqual(model(raw, DELIM+"1")["incoming"], {"%ret": "$result"})


def class_cases():
    yield "http_table", table_search(TABLE), TABLE
    yield "twelve_rows", table_search(TWELVE), TWELVE
    yield "bounded_hit", table_search(TABLE[:128], "b>=128 || "), TABLE[:128]+[1]*128
    yield "bounded_miss", table_search(TABLE[:128], "b<128 && "), TABLE[:128]+[0]*128
    yield "short_table", table_search(TABLE[:95], "b<95 && "), TABLE[:95]+[0]*161
    for label, expr, pred in [
        ("markup", "b<32 || b==34 || b==92 || b==60 || b==38",
         lambda b: b < 32 or b in (34, 92, 60, 38)),
        ("ranges", "(b.wrapping_sub(33) < 18) | (b > 200)", lambda b: 33 <= b < 51 or b > 200),
        ("mask", "((0xA555AA555AA55A55u64 >> (b & 63)) & 1)!=0",
         lambda b: 0xA555AA555AA55A55 >> (b & 63) & 1),
        ("signed", "(b as i8) < -25", lambda b: 128 <= b < 231),
        ("delim_many", "matches!(b, 1|8|25|41|58|63|89|98|115|181|213|255)",
         lambda b: b in (1, 8, 25, 41, 58, 63, 89, 98, 115, 181, 213, 255)),
        ("compound", "((b ^ 3).wrapping_add(9) & 31) < 7", lambda b: ((b ^ 3)+9) & 31 < 7),
    ]:
        yield label, search(expr, 0), [pred(i) for i in range(256)]


def class_test(src, values):
    def test(self):
        site = model(compile_ir(src), NIBBLE)
        self.assertEqual(site["cert"], CLASS if values == TWELVE else NIBBLE)
        self.assertEqual(class_members(site), [i for i, x in enumerate(values) if x])
        self.assertEqual(site["tv_proof"]["status"], "proved_unsat")
    return test


def scan_test(src, d, u):
    def test(self):
        raw = compile_ir(src, u)
        with module(raw) as mod:
            fn = Function(mod, "probe")
            head = max(loops(fn), key=lambda b: sum(v.op == "store" for v in fn.blocks[b]))
            site = Validator(fn, head, SCAN+str(d)).run()
            self.assertEqual(site["tv_proof"]["unroll_factor"], u)
            self.assertEqual(site["tv_proof"]["status"], "proved_unsat")
    return test


class CompiledTests(unittest.TestCase):
    def test_pointer_scans(self):
        for d in range(1, 5):
            src = rust(f"(a:*mut u8,n:usize){{if n<={d}{{return;}}let end=a.add(n);"
                       f"let mut p=a.add({d});while p!=end{{*p=(*p).wrapping_add(*p.sub({d}));"
                       "p=p.add(1);}}")
            with self.subTest(distance=d):
                site = model(compile_ir(src), SCAN+str(d))
                self.assertEqual(site["args"], ["%a", "%n"])

    def test_compiled_peeled_vector(self):
        raw = compile_ir(scan(4), None)
        with module(raw) as m:
            fn = Function(m, "probe")
            head, = [b for b in loops(fn) if any(v.ty == "<4 x i8>" for v in fn.blocks[b])]
            site = Validator(fn, head, SCAN+"4").run()
            self.assertEqual(site["tv_proof"]["unroll_factor"], 1)
            self.assertEqual(site["chunks"], 4)


    def test_cursor(self):
        site = model(compile_ir(CURSOR), DELIM+"1")
        self.assertIn("post_add", site)
        self.assertNotEqual(site["args"][:2], ["%a", "%n"])

    def test_found(self):
        for yes, no, token in (("true", "false", "$found"), ("false", "true", "$not_found")):
            src = rust("(a:*const u8,n:usize)->(usize,bool){for i in 0..n{"
                       f"if *a.add(i)==32{{return (i,{yes})}}}}(n,{no})}}")
            self.assertIn(token, model(compile_ir(src), DELIM+"1")["incoming"].values())

    def test_null_constants(self):
        for yes, no, token in (("true", "false", "const:i1:0"), ("false", "true", "const:i1:1")):
            src = rust("(a:*const u8,n:usize)->(*const u8,bool){for i in 0..n{"
                       f"if *a.add(i)==32{{return (a.add(i),{yes})}}}}(core::ptr::null(),{no})}}")
            site = model(compile_ir(src), DELIM+"1")
            self.assertEqual(set(site["normal_incoming"].values()), {"const:ptr:null", token})

    def test_specialization(self):
        for expr, key in (("b>=128", ASCII), ("b==9", DELIM+"1"),
                          ("(b==5)|(b==9)", DELIM+"2")):
            self.assertEqual(model(compile_ir(search(expr, 0)), NIBBLE)["cert"], key)
        self.assertEqual(model(compile_ir(search("b==d0")), NIBBLE)["args"][-1], "%d0")


for label, cert, source in universal_traps():
    setattr(UniversalTests, "test_trap_" + label, trap_test(cert, source))
for label, source, values in class_cases():
    setattr(CompiledTests, "test_positive_" + label, class_test(source, values))
for generate in (scan, chunks):
    for distance in range(1, 5):
        for factor in (2, 4, 8):
            setattr(CompiledTests, f"test_{generate.__name__}_{distance}_{factor}",
                    scan_test(generate(distance), distance, factor))


COUNTDOWN = POINTER.replace(
    b"  %v = load", b"  %rem = phi i64 [ %n, %entry ], [ %dec, %step ]\n  %v = load"
).replace(b"%done = icmp eq ptr %next, %end",
          b"%dec = sub i64 %rem, 1\n  %done = icmp eq i64 %dec, 0")

NESTED = SUFFIX.replace(b"%slice = getelementptr inbounds nuw i8, ptr %p, i64 %s", b"""
  %a = lshr i64 %s, 1
  %b = sub i64 %s, %a
  %mid = getelementptr inbounds nuw i8, ptr %p, i64 %a
  %slice = getelementptr inbounds nuw i8, ptr %mid, i64 %b""")

ADDITIVE = SUFFIX.replace(b"i64 %n, i64 %s)", b"i64 %rem, i64 %s)").replace(
    b"  %valid =", b"  %n = add i64 %s, %rem\n  %valid =").replace(
    b"  %len = sub i64 %n, %s\n", b"")


JOIN = RAW.replace(b"entry:", b"""dispatch:
  %choose = icmp eq i8 %d, 0
  br i1 %choose, label %left, label %right
left:
  %nonempty = icmp ne i64 %n, 0
  br i1 %nonempty, label %entry, label %skip
right:
  %positive = icmp ult i64 0, %n
  br i1 %positive, label %entry, label %skip
skip:
  ret i64 0
entry:""").replace(b"%empty = icmp eq i64 %n, 0\n  br i1 %empty, label %exit, label %loop",
                   b"br label %loop").replace(b"[ 0, %entry ], [ %i", b"[ %i")
MULTI = JOIN.replace(b"label %entry", b"label %loop").replace(
    b"entry:\n  br label %loop\n", b"").replace(
    b"[ 0, %entry ]", b"[ 0, %left ], [ 1, %right ]")


FUSED = COUNTDOWN.replace(b"fastcc ptr", b"fastcc i1").replace(
    b"[ %next, %step ]", b"[ %next, %loop ]").replace(
    b"[ %dec, %step ]", b"[ %dec, %loop ]").replace(
    b"  br i1 %test, label %hit, label %step\nstep:\n", b"")
FUSED = FUSED[:FUSED.index(b"  br i1 %done")] + b"""  %leave = or i1 %test, %done
  br i1 %leave, label %miss, label %loop
miss:
  %flag = phi i1 [ false, %entry ], [ %test, %loop ]
  ret i1 %flag
}
"""


def canonical_traps():
    for label, old, new in (
        ("fused_flag", b"[ %test, %loop ]", b"[ %done, %loop ]"),
        ("fused_logic", b"or i1 %test", b"and i1 %test"),
        ("fused_bad_bound", b"eq i64 %dec, 0", b"eq i64 %dec, 1"),
        ("fused_last_lane", b"%leave = or i1 %test, %done", b"""%alt = xor i1 %test, %done
  %leave = or i1 %alt, %done"""),
        ("fused_select", b"or i1 %test, %done", b"select i1 %test, i1 false, i1 %done"),
    ):
        assert FUSED.count(old) == 1
        yield label, ASCII, FUSED.replace(old, new)

    for label, old, new in (
        ("double_decrement", b"%rem, 1", b"%rem, 2"),
        ("early_countdown", b"%dec, 0", b"%dec, 1"),
        ("late_countdown", b"%dec, 0", b"%rem, 0"),
        ("increasing_countdown", b"sub i64 %rem", b"add i64 %rem"),
        ("wrong_initial_rem", b"[ %n, %entry ]", b"[ 9, %entry ]"),
        ("reversed_countdown", b"eq i64 %dec", b"ne i64 %dec"),
        ("rem_wrong_pointer_step", b"ptr %cur, i64 1", b"ptr %cur, i64 -1"),
        ("rem_scaled_step", b"getelementptr i8, ptr %cur", b"getelementptr i32, ptr %cur"),
        ("rem_stale_hit", b"ret ptr %cur", b"ret ptr %p"),
        ("rem_zero_only", b"eq i64 %n, 0", b"ne i64 %n, 0"),
    ):
        assert COUNTDOWN.count(old) == 1
        yield label, ASCII, COUNTDOWN.replace(old, new)
    yield "rem_unchecked_add", ASCII, COUNTDOWN.replace(b"i64 %n)", b"i64 %x)").replace(
        b"entry:", b"entry:\n  %n = add i64 %x, -1")
    for label, old, new in (
        ("nested_scale", b"i8, ptr %mid", b"i32, ptr %mid"),
        ("inner_scale", b"i8, ptr %p, i64 %a", b"i32, ptr %p, i64 %a"),
        ("end_scale", b"i8, ptr %p, i64 %n", b"i16, ptr %p, i64 %n"),
        ("offset_duplicate", b"%mid, i64 %b", b"%mid, i64 %a"),
        ("nested_sub_reverse", b"sub i64 %n, %s", b"sub i64 %s, %n"),
        ("nested_lost_bits", b"%len = sub i64 %n, %s", b"""%lo = trunc i64 %s to i32
  %hi = trunc i64 %n to i32
  %short = sub i32 %hi, %lo
  %len = zext i32 %short to i64"""),
        ("nested_signed_guard", b"ule i64 %s", b"sle i64 %s"),
        ("nested_bad_origin", b"%b = sub i64 %s, %a", b"%b = add i64 %s, %a"),
    ):
        assert NESTED.count(old) == 1
        yield label, ASCII, NESTED.replace(old, new)
    for label, flags in (("wrap", b""), ("signed_wrap", b"nsw "), ("unsigned_wrap", b"nuw ")):
        yield label, ASCII, ADDITIVE.replace(b"add i64", b"add " + flags + b"i64").replace(
            b"ule i64 %s, %n", b"ne i64 %s, %n").replace(
            b"getelementptr i8", b"getelementptr inbounds nuw i8")
    yield "partial_join_guard", NIBBLE, JOIN.replace(b"ult i64 0, %n", b"ule i64 0, %n")
    yield "sibling_length", ASCII, SUFFIX.replace(
        b"  %len = sub i64 %n, %s\n", b"").replace(
        b"skip:", b"skip:\n  %len = sub i64 %n, %s")
    yield "dense_countdown", NIBBLE, COUNTDOWN.replace(b"slt i8 %v, 0", b"ne i8 %v, 32")
    yield "foreign_gep_root", ASCII, NESTED.replace(b"i64 %s)", b"i64 %s, ptr %foreign)").replace(
        b"i8, ptr %p, i64 %n", b"i8, ptr %foreign, i64 %n")
    yield "wrong_remaining_end", DELIM+"1", RAW.replace(
        b"%done = icmp eq i64 %next, %n", b"""%rem = sub i64 %n, %i
  %done = icmp eq i64 %rem, 0""")
    yield "rem_count_ne", COUNT, rust(
        "(mut p:*const u8,mut n:usize,d:u8)->usize{let mut c=0;while n!=0{"
        "c+=(*p!=d) as usize;p=p.add(1);n-=1;}c}")
    yield "rem_count_weight", COUNT, rust(
        "(mut p:*const u8,mut n:usize,d:u8)->usize{let mut c=0;while n!=0{"
        "c+=2*(*p==d) as usize;p=p.add(1);n-=1;}c}")


class CanonicalTests(unittest.TestCase):
    def test_trap_narrow_plan_adjustment(self):
        key, src = next((k, source) for label, k, source in positives() if label == "sum32")
        raw = compile_ir(src)
        with module(raw) as mod:
            fn = fixture_function(mod, raw)
            hint = dict(symbol=fn.symbol, block=loops(fn)[0], recommended_cert=key)
        sites, diag = tv.validate_candidates(raw, [hint], emit_plan=True)
        self.assertEqual(sites, [])
        self.assertEqual(diag["reasons"], {"post_add_width": 1})

    def test_trap_forged_length(self):
        # A real, dominating i64 with the right type but the wrong value.
        raw = SUFFIX.replace(b"%len =", b"%bad = add i64 %n, 1\n  %len =")
        with module(raw) as mod:
            fn = fixture_function(mod, raw)
            bad = next(v for v in fn.values.values() if v.op == "add")
            validator = Validator(fn, loops(fn)[0], ASCII)
            entry_proof = validator.proof
            with patch.object(egraph, "propose", return_value=bad), self.assertRaisesRegex(
                    Reject, "end_pointer"):
                validator.run()
            self.assertTrue(entry_proof.checks)
            self.assertGreater(entry_proof.ms, 0)

    def test_trap_forged_origin(self):
        raw = OFFSET.replace(b"%slice =", b"%bad = getelementptr i8, ptr %p, i64 %n\n  %slice =")
        propose = egraph.propose

        def corrupt(goal, choices):
            if goal[0] == "Gep":
                return next(p for p in choices if p.args[-1] is not goal[2])
            return propose(goal, choices)

        with module(raw) as mod:
            fn = fixture_function(mod, raw)
            validator = Validator(fn, loops(fn)[0], DELIM+"1")
            with patch.object(egraph, "propose", corrupt), self.assertRaisesRegex(Reject, "cursor_pointer"):
                validator.run()
            self.assertGreater(validator.proof.ms, 0)

    def test_trap_forged_guard(self):
        raw = COUNTDOWN.replace(b"eq i64 %n, 0", b"eq i64 %n, 7")
        with patch.object(egraph, "propose", side_effect=lambda _, values: next(iter(values), None)):
            with self.assertRaisesRegex(Reject, "length_guard"):
                model(raw, ASCII)

    def test_fused_flag(self):
        self.assertEqual(model(FUSED, ASCII)["incoming"], {"%flag": "$found"})

    def test_guard_join(self):
        self.assertEqual(model(JOIN, NIBBLE)["args"], ["%p", "%n", "%d"])

    def test_trap_unguarded_selected_edge(self):
        raw = MULTI.replace(b"ne i64 %n, 0", b"ne i64 %n, 1")
        with module(raw) as mod:
            fn = fixture_function(mod, raw)
            head, = [b for b in fn.blocks if len(fn.pred[b]) == 3 and fn.blocks[b][0].op == "phi"]
            with self.assertRaisesRegex(Reject, "length_guard"):
                Validator(fn, head, NIBBLE).run()

    def test_one_of_two_preheaders(self):
        raw = b'target triple = "x86_64-unknown-linux-gnu"\n' + MULTI
        with module(raw) as mod:
            fn = fixture_function(mod, raw)
            head, = [b for b in fn.blocks if len(fn.pred[b]) == 3 and fn.blocks[b][0].op == "phi"]
            site = Validator(fn, head, NIBBLE).run()
            self.assertEqual(site["preheader"], "left")
        verify_rewrite(raw, [site])

    def test_nested_geps(self):
        self.assertEqual(model(NESTED, ASCII)["args"], ["%slice", "%len"])

    def test_additive_endpoint(self):
        self.assertEqual(model(ADDITIVE, ASCII)["args"], ["%slice", "%rem"])

    def test_remaining_difference(self):
        raw = RAW.replace(b"%done = icmp eq i64 %next, %n", b"""%rem = sub i64 %n, %next
  %done = icmp eq i64 %rem, 0""")
        self.assertEqual(model(raw, NIBBLE)["args"][1], "%n")

    def test_reassociation(self):
        for op in ("Add", "Mul", "And", "Or", "Xor"):
            target = (op, 3, (op, 5, 7))
            self.assertEqual(egraph.propose((op, (op, 7, 3), 5), [target]), target)
        for first, last in [(("Mul", 9, 8), ("Shl", 9, 3)),
                            (("Ugt", 3, 9), ("Ult", 9, 3)),
                            (("Uge", 3, 9), ("Ule", 9, 3)),
                            (("Sub", ("Sub", 9, 3), 2), ("Sub", 9, ("Add", 3, 2)))]:
            self.assertEqual(egraph.propose(first, [last]), last)


def canonical_sources():
    yield "countdown_flag", ASCII, rust(
        "(mut p:*const u8,mut n:usize)->bool{while n!=0{if *p>=128{return true}"
        "p=p.add(1);n-=1;}false}")
    yield "countdown_table", CLASS, rust(
        f"(mut p:*const u8,mut n:usize)->*const u8{{static T:[u8;256]={TWELVE};"
        "while n!=0{if T[*p as usize]!=0{break}p=p.add(1);n-=1;}p}")
    for label, expr, key in (
        ("ascii", "b>=128", ASCII),
        ("delimiter", "b==d", DELIM+"1"),
        ("two", "matches!(b,10|13)", DELIM+"2"),
        ("three", "matches!(b,34|60|62)", DELIM+"3"),
        ("four", "matches!(b,9|10|13|32)", DELIM+"4"),
        ("controls", "b<32 || b==127", NIBBLE),
        ("digits", "b.is_ascii_digit()", NIBBLE),
    ):
        arg = ",d:u8" if label == "delimiter" else ""
        yield "countdown_" + label, key, rust(
            f"(mut p:*const u8,mut n:usize{arg})->*const u8{{while n!=0{{"
            f"let b=*p;if {expr}{{break}}p=p.add(1);n-=1;}}p}}")
    yield "countdown_index", ASCII, rust(
        "(mut p:*const u8,mut n:usize)->usize{let mut i=0;while n!=0{"
        "if *p>=128{break}p=p.add(1);n-=1;i+=1;}i}")
    yield "ptrdiff", ASCII, rust(
        "(mut p:*const u8,e:*const u8,l:*mut usize)->*const u8{if p>=e{return p}"
        "*l=e.offset_from_unsigned(p);while p!=e{if *p>=128{break}p=p.add(1);}p}")
    yield "nested", ASCII, rust(
        "(p:*const u8,n:usize,a:usize,b:usize,l:*mut usize)->*const u8{"
        "if a>=n||b>=n-a{return p}let mut q=p.add(a).add(b);let e=p.add(n);"
        "*l=e.offset_from_unsigned(q);while q!=e{if *q>=128{break}q=q.add(1);}q}")
    yield "cursor_controls", NIBBLE, CURSOR.replace("==32", "<32")
    yield "cursor_delimiters", DELIM+"2", CURSOR.replace("*a.add(i)==32", "matches!(*a.add(i),13|10)")
    yield "count", COUNT, rust(
        "(mut p:*const u8,mut n:usize,d:u8)->usize{let mut c=0;while n!=0{"
        "c+=(*p==d) as usize;p=p.add(1);n-=1;}c}")
    yield "distance", HAM, rust(
        "(mut p:*const u8,mut q:*const u8,mut n:usize,mut c:usize)->usize{"
        "while n!=0{c+=(*p!=*q) as usize;p=p.add(1);q=q.add(1);n-=1;}c}")


def verify_rewrite(raw, sites):
    plan = dict(schema="pare.llvm.v2", input_sha256=hashlib.sha256(raw).hexdigest(), sites=sites)
    binary = tv.CATALOG.parents[1] / "target/release/pare-llvm"
    with tempfile.TemporaryDirectory() as tmp:
        source, output = Path(tmp) / "input.ll", Path(tmp) / "out.ll"
        source.write_bytes(raw)
        subprocess.run([binary, "rewrite-ll", source, "--plan", "/dev/stdin", "--verify",
                        "-o", output], input=json.dumps(plan).encode(), check=True)
        with module(output.read_bytes()):
            pass


def rewrite_test(src, key):
    def test(self):
        raw = compile_ir(src)
        with patch.object(egraph, "propose", wraps=egraph.propose) as propose:
            sites, diag = tv.validate_candidates(raw, list(tv.byte_candidates(raw, [])), emit_plan=True)
        self.assertEqual(len(sites), 1, diag)
        self.assertTrue(propose.called)
        site, = sites
        self.assertEqual(site["cert"], key)
        self.assertEqual(site["tv_proof"]["status"], "proved_unsat")
        verify_rewrite(raw, sites)
    return test


for label, cert, source in canonical_traps():
    setattr(CanonicalTests, "test_trap_" + label, trap_test(cert, source))
for label, cert, source in canonical_sources():
    setattr(CanonicalTests, "test_rewrite_" + label, rewrite_test(source, cert))


def count_source(expr, seed=False):
    args = ",mut c:usize" if seed else ""
    init = "" if seed else "let mut c=0usize;"
    return rust(f"(s:&[u8]{args})->usize{{{init}for &b in s{{if {expr}{{c+=1}}}}c}}")


UPPERCASE = rust("(p:*mut u8,n:usize){for i in 0..n{let b=*p.add(i);"
                 "*p.add(i)=if (97..=122).contains(&b){b-32}else{b};}}")


def dna_source(mutate=False):
    table = list(range(256))
    for b, c in zip(b"ACGTUMRWSYKVHDBN", b"TGCAAKYWSRMBDHVN", strict=True):
        table[b] = table[b+32] = c
    if mutate:
        table[255] ^= 1
    return rust(f"(a:*const u8,d:*mut u8,n:usize){{static T:[u8;256]={table};"
                "for i in 0..n{*d.add(i)=T[*a.add(n-1-i) as usize]}}")


def wave8_sources():
    yield "constant_pair", DELIM+"2", search("matches!(b,10|13)", 0)
    yield "dynamic_pair", DELIM+"2", search("b==d0 || b==d1", 2)
    yield "count_digits", COUNT_LUT, count_source("b.is_ascii_digit()")
    yield "count_switch", COUNT_LUT, count_source("b==10 || b==13", True)
    yield "count_dense", COUNT_LUT, count_source("b!=0")
    yield "count_class", COUNT_LUT, count_source("(b&7)<3")
    yield "count_single", COUNT, count_source("b==31")
    yield "upper_range", transforms.UPPER, UPPERCASE
    yield "upper_slice", transforms.UPPER, rust("(s:&mut[u8]){for b in s{*b=b.to_ascii_uppercase()}}")
    yield "dna", transforms.DNA, dna_source()
    yield "iupac", REV, lut()


def wave8_traps():
    count = count_source("b.is_ascii_digit()")
    yield "count_weight", COUNT_LUT, count.replace("c+=1", "c+=2")
    yield "count_narrow", COUNT_LUT, count.replace("usize", "u8")
    yield "count_store", COUNT_LUT, count.replace("s:&[u8]", "s:&[u8],p:*mut u8").replace(
        "c+=1", "c+=1;*p=b")
    yield "count_dynamic", COUNT_LUT, count.replace("s:&[u8]", "s:&[u8],v:u8").replace(
        "b.is_ascii_digit()", "b>v")
    yield "count_switch_weight", COUNT_LUT, count_source("b==10 || b==13").replace("c+=1", "c+=2")
    yield "count_early", COUNT_LUT, count.replace("c+=1", "c+=1; if b==50{break}")
    yield "count_stateful", COUNT_LUT, count.replace("c+=1", "c+=1; if c>19{return c}")
    yield "upper_last", transforms.UPPER, UPPERCASE.replace("..=122", "..122")
    yield "upper_lower", transforms.UPPER, UPPERCASE.replace("97..=122", "65..=90").replace("b-32", "b+32")
    yield "upper_shifted", transforms.UPPER, UPPERCASE.replace("*p.add(i)=", "*p.add(i+1)=")
    yield "upper_copy", transforms.UPPER, UPPERCASE.replace("n:usize", "d:*mut u8,n:usize").replace(
        "*p.add(i)=", "*d.add(i)=")
    yield "dna_table", transforms.DNA, dna_source(True)
    yield "dna_forward", transforms.DNA, dna_source().replace("n-1-i", "i")
    yield "dna_case", transforms.DNA, lut()
    yield "iupac_case", REV, dna_source()
    yield "iupac_in_place", REV, lut().replace("a:*const u8,d:*mut u8", "a:*mut u8").replace(
        "*d.add(i)", "*a.add(i)")
    yield "pair_three", DELIM+"2", search("b==d0 || b==d1 || b==d2", 3)
    yield "pair_wrong_byte", DELIM+"2", search("b==d0 || b.wrapping_add(1)==d1", 2)


def compiled_wave8(label, key, src):
    def test(self):
        raw = compile_ir(src)
        scanner = tv.CATALOG.parents[1] / "target/release/pare-ir"
        hints = json.loads(subprocess.check_output([scanner, "/dev/stdin", "--json"],
                                                   input=raw))["findings"]
        self.assertEqual([h["recommended_cert"] for h in hints], [key])
        with patch.dict("os.environ", PARE_TV_SOLVER="both"):
            sites, diag = tv.validate_candidates(raw, hints, emit_plan=True)
        self.assertEqual(len(sites), 1, diag)
        site, = sites
        self.assertEqual(site["cert"], key)
        self.assertEqual(site["tv_proof"]["status"], "proved_unsat")
        self.assertEqual(site["tv_proof"]["solver"], "both")
        if key in transforms.REVERSE:
            self.assertEqual(site["disjoint_pairs"],
                             [dict(a_ptr="%d", b_ptr="%a", len="%n", elem_bytes=1)])
            order = ["%d", "%a"] if key == transforms.DNA else ["%a", "%d"]
            self.assertEqual(site["args"], order + ["%n"])
        if key == COUNT_LUT:
            self.assertRegex(site["args"][2], r"^const_bytes:[\da-f]{64}$")
            self.assertEqual(class_members(site), {
                "count_switch": [10, 13], "count_digits": list(range(48, 58)),
                "count_dense": list(range(1, 256)),
                "count_class": [i for i in range(256) if i & 7 < 3],
            }[label])
            self.assertEqual("post_add" in site, label == "count_switch")
        if label == "constant_pair":
            self.assertEqual(set(site["args"][2:]), {"const:i8:10", "const:i8:13"})
        verify_rewrite(raw, sites)
    return test


def composed_count():
    def lane(label, key, ptr, acc, root, step):
        return f"""
  %b{key} = load i8, ptr %{ptr}
  switch i8 %b{key}, label %merge{key} [ i8 23, label %hit{key} i8 47, label %hit{key} ]
hit{key}:
  %inc{key} = add i64 %{acc}, 1
  br label %merge{key}
merge{key}:
  %acc{key} = phi i64 [ %inc{key}, %hit{key} ], [ %{acc}, %{label} ]
  %p{key} = getelementptr i8, ptr %{root}, i64 {step}"""

    return f"""
target triple = "x86_64-unknown-linux-gnu"
define i64 @probe(ptr %p, i64 %n) {{
start:
  %end = getelementptr i8, ptr %p, i64 %n
  %byte = load i8, ptr %p
  %x = icmp eq i8 %byte, 23
  %y = icmp eq i8 %byte, 47
  %test = or i1 %x, %y
  %seed = zext i1 %test to i64
  %startptr = getelementptr i8, ptr %p, i64 1
  %left = sub i64 %n, 1
  %rem = and i64 %left, 1
  %zero = icmp eq i64 %rem, 0
  br i1 %zero, label %join, label %prefix
prefix:
  %q = phi ptr [ %startptr, %start ], [ %p0, %merge0 ]
  %init = phi i64 [ %seed, %start ], [ %acc0, %merge0 ]
  %i = phi i64 [ 0, %start ], [ %next, %merge0 ]{lane("prefix", 0, "q", "init", "q", 1)}
  %next = add i64 %i, 1
  %stop = icmp eq i64 %next, %rem
  br i1 %stop, label %join, label %prefix
join:
  %cursor = phi ptr [ %startptr, %start ], [ %p0, %merge0 ]
  %count = phi i64 [ %seed, %start ], [ %acc0, %merge0 ]
  br label %body
body:
  %src = phi ptr [ %cursor, %join ], [ %p2, %merge2 ]
  %c = phi i64 [ %count, %join ], [ %acc2, %merge2 ]{lane("body", 1, "src", "c", "src", 1)}
{lane("merge1", 2, "p1", "acc1", "src", 2)}
  %done = icmp eq ptr %p2, %end
  br i1 %done, label %exit, label %body
exit:
  ret i64 %acc2
}}
""".encode()


class Wave8TranslationTests(unittest.TestCase):
    def test_composed_switches(self):
        raw = composed_count()
        with module(raw) as m:
            site = Validator(Function(m, "probe"), "prefix", COUNT_LUT).run()
        self.assertEqual(class_members(site), [23, 47])
        self.assertEqual(site["header"], "body")
        verify_rewrite(raw, [site])

    def test_trap_prefix_composition(self):
        for old, new in [
            (b"i8 %byte, 47", b"i8 %byte, 46"),
            (b"i8 47, label %hit2", b"i8 48, label %hit2"),
            (b"add i64 %acc1, 1", b"add i64 %acc1, 2"),
            (b"%src, i64 2", b"%src, i64 3"),
            (b"and i64 %left, 1", b"and i64 %left, 3"),
            (b"%zero, label %join", b"%x, label %join"),
            (b"%seed, %start ], [ %acc0, %merge0 ]\n  br", b"0, %start ], [ %acc0, %merge0 ]\n  br"),
            (b"%test = or", b"store i8 0, ptr %p\n  %test = or"),
        ]:
            raw = composed_count().replace(old, new)
            self.assertNotEqual(raw, composed_count())
            with self.subTest(mutation=new), module(raw) as m, self.assertRaises(Reject):
                Validator(Function(m, "probe"), "prefix", COUNT_LUT).run()

    def test_trap_count_wrong_lut(self):
        with patch.object(byte_class, "synthesize", return_value=bytes(32)):
            with self.assertRaisesRegex(Reject, "count_predicate|reduction_step"):
                model(compile_ir(count_source("b<32")), COUNT_LUT)

    def test_trap_dead_dispatch(self):
        for condition, edges in [
            ("ult i64 %n, 32", "label %entry, label %large"),
            ("ule i64 %n, 63", "label %entry, label %large"),
            ("uge i64 %n, 64", "label %large, label %entry"),
            ("ugt i64 64, %n", "label %entry, label %large"),
        ]:
            raw = RAW.replace(b"entry:", f"""origin:
  %small = icmp {condition}
  br i1 %small, {edges}
large:
  ret i64 %n
entry:""".encode())
            with self.subTest(condition=condition), self.assertRaisesRegex(Reject, "tiny_trip_count"):
                model(raw, DELIM+"1")

    def test_trap_cap_before_diamond(self):
        raw = RAW.replace(b"entry:", b"""origin:
  %small = icmp ult i64 %n, 32
  br i1 %small, label %fork, label %large
large:
  ret i64 %n
fork:
  %choice = icmp eq i8 %d, 0
  br i1 %choice, label %left, label %right
left:
  br label %entry
right:
  br label %entry
entry:""")
        with self.assertRaisesRegex(Reject, "tiny_trip_count"):
            model(raw, DELIM+"1")
        # The cap on a sibling edge alone cannot veto this loop.
        other = raw.replace(b"large:\n  ret i64 %n", b"large:\n  br label %entry")
        self.assertEqual(model(other, DELIM+"1")["tv_proof"]["status"], "proved_unsat")

    def test_merged_search_cost(self):
        # A large enclosing CFG with two incoming slices and no index use.
        edges = "".join(f"b{i}:\n  br label %b{i+1}\n" for i in range(256))
        raw = ("""define i1 @probe(ptr %a, ptr %b, i64 %x, i64 %y, i1 %choice) {
""" + edges + """b256:
  br i1 %choice, label %left, label %right
left:
  br label %join
right:
  br label %join
join:
  %p = phi ptr [ %a, %left ], [ %b, %right ]
  %n = phi i64 [ %x, %left ], [ %y, %right ]
  %empty = icmp eq i64 %n, 0
  br i1 %empty, label %miss, label %loop
loop:
  %i = phi i64 [ 0, %join ], [ %next, %step ]
  %ptr = getelementptr i8, ptr %p, i64 %i
  %v = load i8, ptr %ptr
  switch i8 %v, label %step [ i8 19, label %hit i8 24, label %hit ]
step:
  %next = add i64 %i, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %miss, label %loop
hit:
  ret i1 true
miss:
  ret i1 false
}
""").encode()
        hints = [dict(symbol="probe", block="loop", recommended_cert=NIBBLE)]
        self.assertEqual(tv.validate_candidates(raw, hints)[0][0]["cert"], DELIM+"2")
        self.assertEqual(tv.validate_candidates(raw, hints, emit_plan=True)[1]["reasons"],
                         {"merged_control_search": 1})
        small = raw.replace(edges.encode(), b"")
        self.assertEqual(tv.validate_candidates(small, hints, emit_plan=True)[0][0]["cert"], DELIM+"2")

    def test_count_columns(self):
        # Fifteen distinct rows, only four nonempty columns.
        values = [b for b in range(256) if (b >> 4) & (1 << (b & 15))]
        data = [int(b in values) for b in range(256)]
        src = rust(f"(a:*const u8,n:usize)->usize{{static T:[u8;256]={data};let mut c=0;"
                   "for i in 0..n{c+=(T[*a.add(i) as usize]!=0) as usize}c}")
        raw = compile_ir(src)
        site = model(raw, COUNT_LUT)
        self.assertEqual(class_members(site), values)
        verify_rewrite(raw, [site])

    def test_trap_count_two_planes(self):
        src = rust(f"(a:*const u8,n:usize)->usize{{static T:[u8;256]={TWELVE};let mut c=0;"
                   "for i in 0..n{c+=(T[*a.add(i) as usize]!=0) as usize}c}")
        with self.assertRaisesRegex(Reject, "count_lut_planes"):
            model(compile_ir(src), COUNT_LUT)

    def test_model_only(self):
        for key, src in [
            (transforms.LOWER, rust("(s:&mut[u8]){for b in s{*b=b.to_ascii_lowercase()}}")),
            (transforms.REVERSE_BYTES, rust("(a:*const u8,d:*mut u8,n:usize){"
                                            "for i in 0..n{*d.add(i)=*a.add(n-1-i)}}")),
        ]:
            raw = compile_ir(src)
            site = model(raw, key)
            self.assertEqual(site["tv_proof"]["status"], "proved_unsat")
            hint = dict(symbol="probe", block=site["header"], recommended_cert=key)
            with patch.object(tv, "signatures", return_value={}):
                sites, diag = tv.validate_candidates(raw, [hint], emit_plan=True)
                self.assertFalse(sites)
                self.assertEqual(diag["reasons"], {"missing_certificate": 1})


for label, key, src in wave8_sources():
    setattr(Wave8TranslationTests, "test_rewrite_" + label, compiled_wave8(label, key, src))
for label, key, src in wave8_traps():
    setattr(Wave8TranslationTests, "test_trap_" + label, trap_test(key, src))


if __name__ == "__main__":
    unittest.main()

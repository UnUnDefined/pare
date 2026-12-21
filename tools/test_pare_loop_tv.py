"""Run the proof even on loops that pare-ir would normally never suggest."""
import re
import subprocess
import unittest
from unittest.mock import patch

from tools import pare_loop_tv as tv
from tools.pare_tv.llvm import Function, Reject, module
from tools.pare_tv.prove import ASCII, CHECKED, DELIM, HAM, MAX, REV, SCAN, SUM, Validator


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
        with patch("z3.Solver.check", return_value=tv.z3.unknown):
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


if __name__ == "__main__":
    unittest.main()

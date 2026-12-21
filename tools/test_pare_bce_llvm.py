#!/usr/bin/env python3
"""End-to-end pare.bce.v1 validation, CFG rewrites and native execution."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

if __package__:
    from .pare_tv.llvm import Function, module
else:
    from pare_tv.llvm import Function, module

ROOT = Path(__file__).resolve().parents[1]
LLVM = ROOT / "target/release/pare-llvm"
TRIPLE = 'target triple = "x86_64-unknown-linux-gnu"\n'
DIRECT = TRIPLE + """
declare void @panic_bounds_check(i64, i64)
define i64 @direct(i1 %a, i1 %b) {
first:
  br i1 %a, label %panic, label %second
second:
  br i1 %b, label %done, label %panic
done:
  ret i64 7
panic:
  %i = phi i64 [ 1, %first ], [ 2, %second ]
  %j = phi i64 [ 10, %first ], [ 20, %second ]
  call void @panic_bounds_check(i64 %i, i64 %j)
  unreachable
}
"""
LOOP = TRIPLE + """
declare void @panic_bounds_check(i64, i64)
define i64 @count(i64 %n, i64 %len) {
entry:
  %empty = icmp eq i64 %n, 0
  br i1 %empty, label %exit, label %head
head:
  %i = phi i64 [ 0, %entry ], [ %next, %body ]
  %ok = icmp ult i64 %i, %len
  br i1 %ok, label %body, label %panic
body:
  %next = add nuw i64 %i, 1
  %end = icmp eq i64 %next, %n
  br i1 %end, label %exit, label %head
panic:
  %idx = phi i64 [ %i, %head ]
  call void @panic_bounds_check(i64 %idx, i64 %len)
  unreachable
exit:
  %result = phi i64 [ 0, %entry ], [ %next, %body ]
  ret i64 %result
}
"""


def edge(block="head", keep="body", drop="panic"):
    return dict(block=block, keep_block=keep, drop_block=drop, panic_kind="panic_bounds_check")


def eliminate(block="first", keep="second"):
    return dict(kind="eliminate", function="direct", **edge(block, keep),
                check_reason="dom_guard", proof={"details": ['"valid"', -3.25, None, True, "🐍"]})


def ssa(name, ty="i64"):
    return dict(op="ssa", name="%" + name, ty=ty)


def const(val, ty="i64"):
    return dict(op="const", val=val, ty=ty)


def binary(op, lhs, rhs, ty="i64"):
    return dict(op=op, ty=ty, lhs=lhs, rhs=rhs)


def cmp(lhs, rhs, pred="ule", ty="i64"):
    return dict(binary("icmp", lhs, rhs, ty), pred=pred)


def version(**changes):
    site = dict(kind="version_loop", function="count", preheader="entry", header="head",
                blocks=["head", "body"], guard=cmp(ssa("n"), ssa("len")),
                eliminations=[edge()], proof={})
    return {**site, **changes}


def plan(ir, sites):
    return dict(schema="pare.bce.v1", input_sha256=hashlib.sha256(ir.encode()).hexdigest(),
                sites=sites, diagnostics=[{"ok": True, "score": -1e-8}], stats={"sites": len(sites)})


class BCE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(["cargo", "build", "--release", "--locked", "--bin", "pare-llvm"],
                       cwd=ROOT, check=True)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT / "target")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.input = self.root / "input.ll"
        self.output = self.root / "output.ll"
        self.plan = self.root / "plan.json"

    def invoke(self, ir, data, *flags):
        self.input.write_text(ir)
        self.plan.write_text(data)
        return subprocess.run([LLVM, "bce-ll", self.input, "--plan", self.plan, "-o", self.output,
                               *flags], text=True, capture_output=True, timeout=20)

    def rewrite(self, ir, sites, *flags):
        proc = self.invoke(ir, json.dumps(plan(ir, sites)), *flags)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return self.output.read_text()

    def reject(self, ir, data, message, *flags):
        self.output.write_bytes(b"preserve")
        proc = self.invoke(ir, data, *flags)
        self.assertEqual(proc.returncode, 1, proc)
        self.assertIn(message, proc.stderr)
        self.assertEqual(self.output.read_bytes(), b"preserve")
        self.assertEqual(self.input.read_text(), ir)

    def test_eliminate_shared_panic(self):
        raw = self.rewrite(DIRECT, [eliminate()], "--verify", "--no-post-opt")
        self.assertIn("first:\n  br label %second", raw)
        self.assertIn("%i = phi i64 [ 2, %second ]\n", raw)
        self.assertIn("%j = phi i64 [ 20, %second ]\n", raw)
        self.assertIn("br i1 %b, label %done, label %panic", raw)
        sites = [eliminate(), eliminate("second", "done")]
        raw = self.rewrite(DIRECT, sites, "--no-post-opt")
        self.assertNotIn("br i1", raw)
        self.assertNotIn("phi i64", raw)
        self.assertIn("call void @panic_bounds_check(i64 poison, i64 poison)", raw)
        optimized = self.rewrite(DIRECT, sites, "--post-opt")
        self.assertNotIn("panic:", optimized)
        self.assertNotIn("call void @panic_bounds_check", optimized)
        self.assertIn("ret i64 7", optimized)
        self.assertEqual(self.rewrite(DIRECT, sites), optimized)

    def test_eliminate_last_incoming(self):
        ir = DIRECT.replace("br i1 %b, label %done, label %panic", "br label %done")
        ir = ir.replace(", [ 2, %second ]", "").replace(", [ 20, %second ]", "")
        raw = self.rewrite(ir, [eliminate()], "--no-post-opt")
        self.assertNotIn("phi i64", raw)
        self.assertIn("panic:", raw)
        self.assertNotIn("panic:", self.rewrite(ir, [eliminate()]))

    def test_conditional_entry_and_exit_phis(self):
        raw = self.rewrite(LOOP, [version()], "--no-post-opt", "--verify")
        self.assertIn("br i1 %empty, label %exit, label %pare.bce.guard", raw)
        self.assertIn("label %pare.bce.fast.head, label %head", raw)
        self.assertEqual(raw.count("[ 0, %pare.bce.guard ]"), 2)
        self.assertIn("%idx = phi i64 [ %i, %head ]\n", raw)
        self.assertIn("br i1 %ok, label %body, label %panic", raw)
        fast = raw.split("pare.bce.fast.head:")[1]
        self.assertIn("br label %pare.bce.fast.body", fast)
        self.assertNotIn("%panic", fast)
        self.assertRegex(raw, r"%result = phi i64 .*?, \[ %\d+, %pare.bce.fast.body \]")
        self.assertIn("label %exit, label %pare.bce.fast.head", fast)
        self.rewrite(LOOP, [version()], "--post-opt", "--verify")

    def test_switch_duplicate_exit_edges(self):
        ir = LOOP.replace("br i1 %end, label %exit, label %head",
                          "switch i64 %next, label %head [ i64 1, label %exit i64 2, label %exit ]")
        ir = ir.replace("[ %next, %body ]\n  ret", "[ %next, %body ], [ %next, %body ]\n  ret")
        raw = self.rewrite(ir, [version()], "--no-post-opt")
        result = next(line for line in raw.splitlines() if "%result = phi" in line)
        self.assertEqual(result.count("%pare.bce.fast.body"), 2)
        self.assertRegex(raw, r"switch i64 %\d+, label %pare.bce.fast.head")
        self.rewrite(ir, [version()])

    def test_long_ssa_names(self):
        prefix = "v" * 1199
        ir = LOOP.replace("%n,", "%" + prefix + "0,").replace("%n\n", "%" + prefix + "0\n")
        ir = ir.replace("%len", "%" + prefix + "1")
        site = version(guard=cmp(ssa(prefix + "0"), ssa(prefix + "1")))
        raw = self.rewrite(ir, [site], "--no-post-opt")
        self.assertIn(f"freeze i64 %{prefix}0", raw)
        self.assertIn(f"freeze i64 %{prefix}1", raw)
        self.assertIn("icmp ule i64 %pare.bce.frz, %pare.bce.frz1", raw)
        for path in (self.input, self.output):
            subprocess.run([LLVM, "compile-ll", path, "-o", path.with_suffix(".o")], check=True)

    def test_unnamed_slots(self):
        ir = LOOP.replace("%n,", "%0,").replace("%n\n", "%0\n").replace("%len", "%1")
        ir = ir.replace("entry:\n", "").replace("%entry", "%2")
        ir = ir.replace("%empty", "%3").replace("head:", "4:").replace("%head", "%4")
        site = version(preheader="2", header="4", blocks=["4", "body"],
                       guard=cmp(ssa("0"), ssa("1")), eliminations=[edge("4")])
        raw = self.rewrite(ir, [site], "--no-post-opt")
        self.assertIn("pare.bce.fast.4:", raw)
        self.assertIn("freeze i64 %0", raw)
        self.assertIn("freeze i64 %1", raw)
        self.assertIn("icmp ule i64 %pare.bce.frz, %pare.bce.frz1", raw)
        # Each SSA leaf is frozen exactly once even when reused in the fast clone
        self.assertEqual(raw.count("freeze i64 %0"), 1)
        self.assertEqual(raw.count("freeze i64 %1"), 1)

    def test_guard_grammar(self):
        value = ssa("n")
        ops = "add sub mul and or xor lshr shl udiv".split()
        for op in ops:
            value = binary(op, value, const(3))
        for op, ty in [("trunc", "i8"), ("zext", "i16"), ("sext", "i32"), ("zext", "i64")]:
            value = dict(op=op, arg=value, ty=ty)
        select = dict(op="select", cond=cmp(ssa("n"), const(0), "ne"),
                      ty="i64", t=value, f=const(2**64-1))
        preds = "eq ne ult ule ugt uge slt sle sgt sge".split()
        tests = [cmp(ssa("n"), const(1), pred) for pred in preds]
        tests += [cmp(select, const(1)), dict(op="not", arg=dict(op="const_bool", val=False))]
        guard = dict(op="and", args=[version()["guard"], dict(op="or", args=tests)])
        raw = self.rewrite(LOOP, [version(guard=guard)], "--no-post-opt")
        for pred in preds:
            self.assertIn("icmp " + pred + " i64", raw)
        for op in [*ops, "trunc", "sext", "zext", "select"]:
            self.assertIn(" = " + op + " ", raw)

    def test_bad_json_and_schema(self):
        site = version()
        good = plan(LOOP, [site])
        raw = json.dumps(good)
        cases = [
            (dict(good, input_sha256="0" * 64), "input_sha256"),
            (dict(good, schema="pare.llvm.v2"), "schema"),
            (dict(good, sites=[]), "nonempty"),
            (dict(good, invalid=0), "unknown field"),
            (dict(good, sites=[dict(site, invalid=0)]), "unknown field"),
            (dict(good, sites=[dict(site, kind="skip")]), "unknown BCE site"),
            (dict(good, sites=[{k: v for k, v in site.items() if k != "proof"}]), "missing proof"),
            (dict(good, sites=[dict(site, eliminations=[dict(edge(), other=1)])]), "unknown field"),
            (raw.replace('"sites": [', '"sites": [], "sites": ['), "duplicate"),
            (raw.replace('"proof": {}', r'"proof": {"x":false,"\u0078":null}'), "duplicate"),
            (raw.replace('"stats": {', '"stats": {"z":1.0, "z":1,'), "duplicate"),
            (raw.replace('"proof": {}', r'"proof": {"x":"\j"}'), "escape"),
            (raw.replace('"ok": true', '"ok": 01'), "expected"),
            (raw + " false", "malformed"),
        ]
        for data, message in cases:
            with self.subTest(data=data):
                self.reject(LOOP, data if isinstance(data, str) else json.dumps(data), message)
        self.reject(LOOP, raw, "unsupported argument", "--post-opt", "--no-post-opt")
        self.reject(DIRECT, json.dumps(plan(DIRECT, [dict(eliminate(), check_reason="")])), "string")

    def test_invalid_sites(self):
        cases = [
            ([version(function="missing")], "unknown function"),
            ([version(header="missing")], "unknown block"),
            ([version(blocks=[])], "nonempty"),
            ([version(blocks=["body", "head"])], "first loop block"),
            ([version(blocks=["head", "body", "entry"])], "preheader in loop"),
            ([version(blocks=["head", "head"])], "duplicate loop block"),
            ([version(blocks=["head"])], "outside loop predecessor"),
            ([version(eliminations=[])], "nonempty"),
            ([version(eliminations=[edge(), edge()])], "duplicate loop elimination"),
            ([version(eliminations=[edge(keep="panic")])], "conditional branch"),
            ([version(eliminations=[edge(drop="exit")])], "conditional branch"),
            ([version(eliminations=[edge("entry", "head", "exit")])], "invalid or duplicate"),
            ([version(eliminations=[edge(keep="panic", drop="body")])], "invalid or duplicate"),
            ([version(eliminations=[dict(edge(), panic_kind="unknown")])], "panic_kind"),
            ([version(), version()], "overlapping"),
            ([dict(eliminate("head", "body"), function="count"), version()], "overlapping"),
        ]
        for sites, reason in cases:
            with self.subTest(sites=sites):
                self.reject(LOOP, json.dumps(plan(LOOP, sites)), reason)

    def test_unsupported_ir(self):
        bad_pre = LOOP.replace("br i1 %empty, label %exit, label %head",
                               "switch i64 %n, label %head [ i64 0, label %exit ]")
        twice = LOOP.replace("label %exit, label %head\nhead:", "label %head, label %head\nhead:")
        twice = twice.replace("[ 0, %entry ], [ %next, %body ]\n  %ok",
                              "[ 0, %entry ], [ 0, %entry ], [ %next, %body ]\n  %ok")
        twice = twice.replace("[ 0, %entry ], [ %next, %body ]\n  ret", "[ %next, %body ]\n  ret")
        cases = [
            (LOOP.replace("i64 %idx,", "i64 %i,"), "non-LCSSA"),
            (LOOP.replace("body:\n", "body:\n  %ptr = alloca i64\n"), "unsupported instruction"),
            (bad_pre, "preheader must end in a branch"),
            (twice, "multiple preheader edges"),
        ]
        for ir, reason in cases:
            with self.subTest(reason=reason):
                self.reject(ir, json.dumps(plan(ir, [version()])), reason)

    def test_bad_guards(self):
        cond = version()["guard"]
        cases = [
            (cmp(ssa("missing"), const(1)), "unknown SSA"),
            (cmp(ssa("i"), const(1)), "loop-variant"),
            (cmp(ssa("result"), const(1)), "does not dominate"),
            (cmp(ssa("empty"), const(1)), "wrong type"),
            (cmp(ssa("n"), const(2, "i8")), "mismatched"),
            (cmp(ssa("n"), const(-1)), "invalid digit"),
            (cmp(ssa("n"), const(1.0)), "invalid digit"),
            (cmp(ssa("n"), const(True)), "unsigned"),
            (cmp(const(256, "i8"), const(1, "i8"), ty="i8"), "out of range"),
            (dict(cond, pred="true"), "predicate"),
            (dict(cond, ty="u64"), "integer type"),
            (dict(cond, unused=None), "unknown field"),
            (dict(op="and", args=[]), "nonempty"),
            (dict(op="not", arg=ssa("n")), "boolean guard op"),
            (dict(op="const_bool", val=1), "expected boolean"),
            (cmp(dict(op="sext", ty="i64", arg=ssa("n")), const(1)), "cast width"),
            (cmp(dict(op="trunc", ty="i64", arg=const(2, "i8")), const(1)), "cast width"),
        ]
        for op, rhs, why in [("udiv", const(0), "nonzero"), ("udiv", ssa("len"), "nonzero"),
                             ("shl", const(64), "shift"), ("lshr", const(100), "shift"),
                             ("lshr", ssa("n"), "shift"), ("sdiv", const(1), "unknown integer")]:
            cases.append((cmp(binary(op, ssa("n"), rhs), const(0)), why))
        for guard, reason in cases:
            with self.subTest(guard=guard):
                self.reject(LOOP, json.dumps(plan(LOOP, [version(guard=guard)])), reason)

    def native(self, label, path):
        obj = self.root / (label + ".o")
        exe = self.root / label
        subprocess.run([LLVM, "compile-ll", path, "-o", obj, "--verify", "--cpu", "native"],
                       check=True)
        subprocess.run(["rustc", "-O", "--edition=2021", "--crate-name", "harness",
                        "-C", f"link-arg={obj}", "-o", exe, "-"], text=True, input=HARNESS,
                       check=True)
        proc = subprocess.run([exe], capture_output=True, timeout=10)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.count(b"panic=false"), 20)
        self.assertEqual(proc.stdout.count(b"panic=true"), 6)
        self.assertEqual(proc.stderr.count(b"index out of bounds"), 6)
        return proc.stdout, proc.stderr

    def check_rust(self, flags):
        # The masked check carries its computed index to the panic block.
        # Request an exit PHI there, without changing rustc's optimization level.
        ir = subprocess.check_output(
            ["rustc", "--crate-type=lib", "--crate-name", "loops", "--edition=2021",
             "--emit=llvm-ir", "-O", "-Ctarget-cpu=native", "-Cpasses=lcssa", *flags,
             "-o", "-", "-"],
            text=True, input=RUST)
        with module(ir.encode()) as mod:
            sites = [rust_site(Function(mod, name)) for name in ("single", "multi", "based", "masked")]
        self.assertEqual([len(s["eliminations"]) for s in sites], [1, 2, 1, 2])
        raw = self.rewrite(ir, sites, "--no-post-opt")
        self.assertEqual(raw.count("pare.bce.guard:"), 4)
        baseline = self.native("original", self.input)
        self.assertEqual(self.native("raw", self.output), baseline)
        optimized = self.rewrite(ir, sites, "--post-opt", "--verify")
        self.assertEqual(self.native("optimized", self.output), baseline)
        # Rustc can vectorize a safe prefix of simple loops. The masked
        # bounds check blocks even that optimization at normal -O.
        for site in sites:
            name = site["function"]
            if not flags and name != "masked":
                continue
            original, cloned, post = [
                text.split("@" + name + "(", 1)[1].split("\n}", 1)[0]
                for text in (ir, raw, optimized)
            ]
            self.assertNotIn("vector.body", original)
            self.assertNotIn("vector.body", cloned)
            self.assertNotRegex(cloned, r"<\d+ x i32>")
            self.assertRegex(post, r"add <(?:4|8|16) x i32>")
            self.assertRegex(post, r"store <(?:4|8|16) x i32>")

    def test_rust_optimized_loops(self):
        self.check_rust([])

    def test_rust_post_bce_vectorization(self):
        self.check_rust(["-Cno-vectorize-loops"])


def rust_site(fn):
    """Identify the scalar check chain by CFG, independent of rustc block numbers."""
    header, = fn.pred["panic"]
    checks, blocks = [], [header]
    while True:
        bb = blocks[-1]
        panic = [s for s in fn.succ[bb] if s.startswith("panic")]
        if not panic:
            break
        drop, = panic
        keep, = set(fn.succ[bb]) - {drop}
        checks.append(edge(bb, keep, drop))
        blocks.append(keep)
    assert header in fn.succ[blocks[-1]]
    pre, = set(fn.pred[header]) - set(blocks)
    n, dst = ssa("n"), ssa("dst.1")
    guard = cmp(n, dst)
    if fn.symbol == "multi":
        guard = dict(op="and", args=[guard, cmp(n, ssa("src.1"))])
    if fn.symbol == "masked":
        guard = dict(op="and", args=[guard, cmp(ssa("mask"), ssa("src.1"), "ult")])
    if fn.symbol == "based":
        end = binary("add", ssa("base"), n)
        guard = dict(op="and", args=[cmp(ssa("base"), end), cmp(end, dst)])
    return version(function=fn.symbol, header=header, preheader=pre, blocks=blocks,
                   guard=guard, eliminations=checks)


RUST = r"""
#[no_mangle]
pub fn single(dst: &mut [u32], n: usize) {
    for i in 0..n { dst[i] = dst[i].wrapping_add(1); }
}
#[no_mangle]
pub fn multi(dst: &mut [u32], src: &[u32], n: usize) {
    for i in 0..n { dst[i] = src[i].wrapping_add(1); }
}
#[no_mangle]
pub fn masked(dst: &mut [u32], src: &[u32], mask: usize, n: usize) {
    for i in 0..n {
        let _ = src[i & mask];
        dst[i] = dst[i].wrapping_add(1);
    }
}
#[no_mangle]
pub fn based(dst: &mut [u32], base: usize, n: usize) {
    for i in 0..n {
        let tail = &mut dst[base..];
        tail[i] = tail[i].wrapping_add(1);
    }
}
"""

HARNESS = r"""
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::io::Write;

extern "Rust" {
    fn single(dst: &mut [u32], n: usize);
    fn multi(dst: &mut [u32], src: &[u32], n: usize);
    fn based(dst: &mut [u32], base: usize, n: usize);
    fn masked(dst: &mut [u32], src: &[u32], mask: usize, n: usize);
}

fn run(kind: u8, d: usize, s: usize, base: usize, n: usize) {
    let mut dst: Vec<u32> = (0..d).map(|i| u32::MAX - i as u32).collect();
    let src: Vec<u32> = (0..s).map(|i| (i as u32).wrapping_mul(123456789) ^ u32::MAX).collect();
    let mut expected = dst.clone();
    let mask = 127;
    let count = n.min(d - base).min(match kind {
        1 => s,
        3 if s <= mask => s,
        _ => usize::MAX,
    });
    for i in 0..count {
        let x = if kind == 1 { src[i] } else { dst[base+i] };
        expected[base+i] = x.wrapping_add(1);
    }
    let panic = catch_unwind(AssertUnwindSafe(|| unsafe {
        match kind {
            0 => single(&mut dst, n),
            1 => multi(&mut dst, &src, n),
            2 => based(&mut dst, base, n),
            _ => masked(&mut dst, &src, mask, n),
        }
    })).is_err();
    assert_eq!(panic, n > count);
    assert_eq!(dst, expected);
    println!("{kind} {d} {s} {base} {n} panic={panic}");
    let mut out = std::io::stdout().lock();
    for value in dst { out.write_all(&value.to_le_bytes()).unwrap(); }
}

fn main() {
    std::panic::set_hook(Box::new(|info| eprintln!("{info}")));
    for n in [0, 1, 31, 256, 513] {
        run(0, 513, 0, 0, n);
        run(1, 513, 513, 0, n);
        run(2, 520, 0, 7, n);
        run(3, 513, 128, 0, n);
    }
    run(0, 67, 0, 0, 68);
    run(1, 67, 100, 0, 68);
    run(1, 100, 67, 0, 68);
    run(3, 513, 67, 0, 256);
    run(2, 70, 0, 7, 64);
    run(2, 70, 0, 7, usize::MAX);  // base + n wraps to 6
}
"""


if __name__ == "__main__":
    unittest.main()

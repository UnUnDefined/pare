"""Proof gates, hostile LLVM and native execution through both LLVM commands."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pare_cert_archive as archive
import pare_loop_tv as tv
from pare_tv import fp

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "target/release"
TARGET = 'target triple = "x86_64-unknown-linux-gnu"\n'


def loop(kind, seed="0.0"):
    op, ty = kind.rsplit("_", 1)
    t = {"f32": "float", "f64": "double"}[ty]
    reduction = op in ("dot", "sum")
    ret = t if reduction else "void"
    intrinsic = f"@llvm.fma.{ty}"
    lines = [
        f"define {ret} @example(ptr noalias %d, ptr %s, i64 %n, {t} %alpha, {t} %bias) {{",
        "entry:",
        "%empty = icmp eq i64 %n, 0",
        "br i1 %empty, label %done, label %body",
        "body:",
        "%i = phi i64 [ 0, %entry ], [ %next, %body ]",
    ]
    if reduction:
        lines.append(f"%acc = phi {t} [ {seed}, %entry ], [ %value, %body ]")
    lines += [f"%p = getelementptr {t}, ptr %s, i64 %i", f"%x = load {t}, ptr %p"]
    if op != "sum":
        lines.append(f"%q = getelementptr {t}, ptr %d, i64 %i")
    if op in ("axpy_exact", "fma_saxpy", "add_inplace", "dot"):
        lines.append(f"%y = load {t}, ptr %q")
    if op.startswith("fma_"):
        addend = "%y" if op == "fma_saxpy" else "%bias"
        name = "%z" if op == "fma_relu" else "%value"
        lines.append(f"{name} = call {t} {intrinsic}({t} %x, {t} %alpha, {t} {addend})")
        if op == "fma_relu":
            lines += [f"%cmp = fcmp ogt {t} %z, 0.0", f"%value = select i1 %cmp, {t} %z, {t} 0.0"]
    elif op == "scale":
        lines.append(f"%value = fmul {t} %x, %alpha")
    else:
        rhs = "%x"
        if op in ("dot", "axpy_exact"):
            lines.append(f"%product = fmul {t} %x, " + ("%y" if op == "dot" else "%alpha"))
            rhs = "%product"
        lines.append(f"%value = fadd {t} " + ("%acc" if reduction else "%y") + f", {rhs}")
    if not reduction:
        lines.append(f"store {t} %value, ptr %q")
    lines += [
        "%next = add i64 %i, 1",
        "%end = icmp eq i64 %next, %n",
        "br i1 %end, label %done, label %body",
        "done:",
    ]
    if reduction:
        lines += [f"%out = phi {t} [ {seed}, %entry ], [ %value, %body ]", f"ret {t} %out"]
    else:
        lines.append("ret void")
    lines += ["}", f"declare {t} {intrinsic}({t}, {t}, {t})"]
    return TARGET + "\n".join(lines) + "\n"


def validate(kind, ir, mode="0"):
    hint = dict(symbol="example", header_bb="body", recommended_cert="fp:" + kind)
    with patch.dict(os.environ, PARE_FP_REASSOC=mode, PARE_TV_SOLVER="bitwuzla"):
        return tv.validate_candidates(ir.encode(), [hint], emit_plan=True)


class FPValidation(unittest.TestCase):
    def test_exact_and_opt_in(self):
        for key, abi in fp.ABIS.items():
            kind = key[3:]
            with self.subTest(cert=key):
                self.assertEqual(tv.signatures()[key], abi)
                ir = loop(kind)
                if key in fp.REDUCTIONS:
                    sites, d = validate(kind, ir)
                    self.assertFalse(sites)
                    self.assertEqual(d["reasons"], {"fp_reassoc_disabled": 1})
                sites, d = validate(kind, ir, "1" if key in fp.REDUCTIONS else "0")
                self.assertEqual(len(sites), 1, d)
                (site,) = sites
                self.assertEqual(site["tv_proof"]["solver"], "bitwuzla")
                self.assertEqual(site["cert"], key)
                self.assertNotIn("post_add", site)

    def test_exact_same_buffer(self):
        for ty in ("f32", "f64"):
            for op in ("scale", "add_inplace", "axpy_exact"):
                kind = f"{op}_{ty}"
                ir = loop(kind).replace("ptr %s, i64 %i", "ptr %d, i64 %i")
                sites, d = validate(kind, ir)
                self.assertEqual(len(sites), 1, d)
                self.assertEqual(sites[0]["args"][:2], ["%d", "%d"])

    def test_flags_and_seeds(self):
        for ty in ("f32", "f64"):
            kind = "sum_" + ty
            ir = loop(kind).replace("fadd ", "fadd reassoc ")
            sites, d = validate(kind, ir)
            self.assertEqual(len(sites), 1, d)
            self.assertEqual(sites[0]["tv_proof"]["fp_policy"], "ir_reassoc")
            for seed in ("%bias", "-0.0", "1.0"):
                sites, d = validate(kind, loop(kind, seed), "1")
                self.assertEqual(len(sites), 1, d)
                token = sites[0]["post_add"]
                if seed == "-0.0":
                    self.assertEqual(token, f"const:{ty}:{1 << (int(ty[1:])-1)}")
                elif seed == "%bias":
                    self.assertEqual(token, seed)
            kind = "fma_saxpy_" + ty
            ir = loop(kind).replace("llvm.fma", "llvm.fmuladd").replace("= call ", "= call contract ")
            sites, d = validate(kind, ir)
            self.assertEqual(len(sites), 1, d)
            sites, d = validate(kind, loop("axpy_exact_" + ty), "1")
            self.assertEqual(len(sites), 1, d)
            self.assertEqual(sites[0]["tv_proof"]["fp_policy"], "opt_in")

    def test_opt_in_affine(self):
        kind = "fma_affine_f64"
        ir = (
            loop(kind)
            .replace(
                "call double @llvm.fma.f64(double %x, double %alpha, double %bias)",
                "fmul double %x, %alpha\n%v = fadd double %value, %bias",
            )
            .replace("store double %value", "store double %v")
        )
        self.assertFalse(validate(kind, ir)[0])
        sites, d = validate(kind, ir, "1")
        self.assertEqual(len(sites), 1, d)


def attacks():
    for ty in ("f32", "f64"):
        t = "float" if ty == "f32" else "double"
        wrong = "i64" if ty == "f32" else "float"
        add, scale, axpy, fused, relu, dot, total = [
            x + "_" + ty
            for x in ("add_inplace", "scale", "axpy_exact", "fma_saxpy", "fma_relu", "dot", "sum")
        ]
        yield "strict_sum", total, loop(total), "0"
        yield "strict_dot", dot, loop(dot), "0"
        yield "invalid_opt_in", total, loop(total), "true"
        yield "contraction", fused, loop(axpy), "0"
        yield "unmarked_fmuladd", fused, loop(fused).replace("llvm.fma", "llvm.fmuladd"), "0"
        yield "subtraction", add, loop(add).replace("fadd", "fsub"), "1"
        yield "division", scale, loop(scale).replace("fmul", "fdiv"), "0"
        yield "addition_order", add, loop(add).replace("%y, %x", "%x, %y"), "0"
        yield "product_order", scale, loop(scale).replace("%x, %alpha", "%alpha, %x"), "0"
        yield "axpy_order", axpy, loop(axpy).replace("%y, %product", "%product, %y"), "0"
        yield "stride", scale, loop(scale).replace("add i64 %i, 1", "add i64 %i, 2"), "0"
        yield "gep_scale", add, loop(add).replace(f"getelementptr {t}", f"getelementptr {wrong}"), "0"
        yield "overlap", axpy, loop(axpy).replace("ptr noalias", "ptr"), "1"
        yield "shifted", add, loop(add).replace(
            f"%y = load {t}, ptr %q",
            f"%prev = getelementptr {t}, ptr %q, i64 -1\n%y = load {t}, ptr %prev",
        ), "0"
        yield "alias_fma", fused, loop(fused).replace("ptr %s, i64 %i", "ptr %d, i64 %i"), "0"
        yield "negative_zero", relu, loop(relu).replace(f"%z, {t} 0.0", f"%z, {t} -0.0"), "1"
        yield "unordered", relu, loop(relu).replace("ogt", "ugt"), "1"
        yield "tie", relu, loop(relu).replace("ogt", "oge"), "0"
        yield "effect", add, loop(add).replace("%next = ", f"store {t} %x, ptr %d\n%next = "), "0"
        yield "volatile", add, loop(add).replace("= load ", "= load volatile "), "1"
        yield "extra_call", add, loop(add).replace(
            "%next = ", "call void @effect()\n%next = "
        ) + "declare void @effect()\n", "0"
        yield "zero", total, loop(total).replace("icmp eq i64 %n, 0", "icmp eq i64 %n, 1"), "1"
        yield "wrong_exit", dot, loop(dot).replace("[ %value, %body ]\nret", "[ %acc, %body ]\nret"), "1"
        yield "variant_alpha", scale, loop(scale).replace("%x, %alpha", "%x, %x"), "1"
        yield "poison", scale, loop(scale).replace("%x, %alpha", "%x, poison"), "0"
        yield "off_by_one", total, loop(total).replace("icmp eq i64 %next", "icmp eq i64 %i"), "1"
        yield "unlicensed_fma", dot, loop(dot).replace("fadd ", "fadd reassoc "), "0"


def trap(kind, ir, mode):
    def test(self):
        sites, d = validate(kind, ir, mode)
        self.assertFalse(sites, d)
        self.assertEqual(d["rejected"], 1)
        self.assertFalse({"invalid_ir", "invalid_ssa"}.intersection(d["reasons"]), d)
        self.assertFalse(any(s.startswith("unsupported_ir_") for s in d["reasons"]), d)

    return test


for label, kind, ir, mode in attacks():
    setattr(FPValidation, "test_trap_" + label + "_" + kind[-3:], trap(kind, ir, mode))


def rust_loops():
    """Real slice loops. A constant multiplier keeps rustc's multiply in source order."""
    functions, declarations, tests = [], [], []
    for key in sorted(fp.ABIS):
        name = key[3:]
        op, ty = name.rsplit("_", 1)
        if key in fp.REDUCTIONS:
            dot = op == "dot"
            args = f"a: &[{ty}]" + (f", b: &[{ty}]" if dot else "")
            invoke = "black_box(&a)" + (", black_box(&b)" if dot else "")
            end = "a.len().min(b.len())" if dot else "a.len()"
            term = "a[i]*b[i]" if dot else "a[i]"
            signature = f"({args}, seed: {ty}) -> {ty}"
            body = f"let mut x=seed; for i in 0..{end} {{ x+={term}; }} x"
            functions.append(f"#[unsafe(no_mangle)] pub fn {name}{signature} {{ {body} }}")
            declarations.append(f"fn {name}{signature};")
            tol = "1e-5" if ty == "f32" else "1e-12"
            tests.append(f"""
            {{
                #[inline(never)]
                fn baseline{signature} {{ {body} }}
                for n in (0..=132).chain([1027,4096,65536]) {{
                    let mut left=vec![0.0 as {ty};n+16];
                    let mut right=vec![0.0 as {ty};n+16];
                    let a=aligned(&mut left,n);
                    let b=aligned(&mut right,n);
                    for i in 0..n {{
                        a[i]=((i%31+1) as {ty})/31.0;
                        b[i]=((i%23+1) as {ty})/23.0;
                    }}
                    let seed: {ty} = if n == 0 {{ -0.0 }} else {{ 0.375 }};
                    let reference=baseline({invoke},seed);
                    let actual=unsafe {{ {name}({invoke},seed) }};
                    if n<64 {{ assert_eq!(reference.to_bits(),actual.to_bits()); }}
                    // A long sequential f32 fold accumulates its own error.
                    // Compare both orders to compensated binary64 accumulation.
                    let mut exact=seed as f64;
                    let mut correction=0.0;
                    for i in 0..n {{
                        let v=({ "a[i] as f64 * b[i] as f64" if dot else "a[i] as f64" })-correction;
                        let next=exact+v;
                        correction=(next-exact)-v;
                        exact=next;
                    }}
                    let error=(actual as f64-exact).abs()/exact.abs().max(1.0);
                    let delta=(actual-reference).abs()/reference.abs().max(1.0);
                    if cfg!(opt_in) {{ assert!(error < {tol}, "{name} {{n}} {{error}}"); }}
                    else {{ assert_eq!(reference.to_bits(),actual.to_bits()); }}
                    if n<=4096 {{assert!(delta < {tol});}}
                    if n>=4096 {{
                        println!("relative_error {name} n={{n}} {{error:e}} vs_sequential={{delta:e}}");
                        paired("{name}",n,||baseline({invoke},seed),
                            ||unsafe {{ {name}({invoke},seed) }});
                    }}
                }}
            }}
            """)
        else:
            signature = f"(d:&mut [{ty}], s:&[{ty}], alpha:{ty}, bias:{ty})"
            expr = dict(
                scale="s[i]*1.0625",
                add_inplace="d[i]+s[i]",
                axpy_exact="d[i]+s[i]*1.0625",
                fma_saxpy="s[i].mul_add(alpha,d[i])",
                fma_affine="s[i].mul_add(alpha,bias)",
                fma_relu="{let x=s[i].mul_add(alpha,bias);if x>0.0{x}else{0.0}}",
            )[op]
            body = f"for i in 0..d.len().min(s.len()) {{ d[i]={expr}; }}"
            functions.append(f"#[unsafe(no_mangle)] pub fn {name}{signature} {{ {body} }}")
            declarations.append(f"fn {name}{signature};")
            tests.append(f"""
            {{
                #[inline(never)]
                fn baseline{signature} {{ {body} }}
                for n in (0..=132).chain([257,1027]) {{
                    let mut actual: Vec<{ty}> = (0..n+3).map(|j| ((j%19) as {ty}-10.0)*0.17).collect();
                    let mut expected=actual.clone();
                    let mut s: Vec<{ty}> = (0..n).map(|j| (j as {ty}-4.0)*0.731).collect();
                    for (j,x) in [0.0,-0.0,{ty}::INFINITY,{ty}::NEG_INFINITY,{ty}::NAN,
                                  {ty}::from_bits(1),-{ty}::from_bits(1)].into_iter().take(n).enumerate() {{
                        s[n-1-j]=x;
                    }}
                    baseline(&mut expected,&s,1.0000003,-0.0);
                    unsafe {{ {name}(&mut actual,&s,1.0000003,-0.0); }}
                    for (j,(x,y)) in expected.iter().zip(&actual).enumerate() {{
                        if x.to_bits()==y.to_bits() {{ continue; }}
                        // Only opted-in AXPY may contract. Confirm the exact fused
                        // result as well as the numerical tolerance on this corpus.
                        assert!(cfg!(opt_in) && {str(op=="axpy_exact").lower()} && n>=64 && j<n);
                        let old=((j%19) as {ty}-10.0)*0.17;
                        assert_eq!(s[j].mul_add(1.0625,old).to_bits(),y.to_bits());
                        assert!((x-y).abs()/x.abs().max(1.0) < {1e-5 if ty=="f32" else 1e-12});
                    }}
                }}
            }}
            """)
    harness = (ROOT / "tools/wave3_bench.rs").read_text()
    harness += '\nunsafe extern "Rust" {\n' + "\n".join(declarations) + "\n}\n"
    harness += "fn main(){\n" + "\n".join(tests) + "\n}\n"
    return "\n".join(functions), harness


class NativeFP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(
            ["cargo", "build", "--release", "--bin", "pare-llvm", "--bin", "pare-ir"],
            cwd=ROOT,
            check=True,
        )
        cls.tmp = tempfile.TemporaryDirectory(dir=ROOT / "target")
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.work = d = Path(cls.tmp.name)
        cls.catalog = archive.checked()
        archive.emit(cls.catalog, d / "libpare_certs.a")
        source, harness = rust_loops()
        (d / "loops.rs").write_text(source)
        (d / "main.rs").write_text(harness)
        cls.flags = ["rustc", "--edition=2024", "-O", "-Ctarget-cpu=native", "-Cpanic=abort", "-Aunused"]
        subprocess.run([*cls.flags, "--crate-type=lib", "--emit=llvm-ir", "loops.rs"], cwd=d, check=True)

    def rewrite(self, ir, sites, mode):
        d = self.work
        plan = dict(
            schema="pare.llvm.v2", input_sha256=hashlib.sha256(ir.read_bytes()).hexdigest(), sites=sites
        )
        (d / "plan.json").write_text(json.dumps(plan))
        command = [BIN / "pare-llvm", "rewrite-ll", ir, "--plan", "plan.json", "-o", "fast.ll"]
        if mode == "1":
            stale = subprocess.run(
                command, cwd=d, capture_output=True, env=dict(os.environ, PARE_FP_REASSOC="0")
            )
            self.assertNotEqual(stale.returncode, 0)
            self.assertIn(b"fp_reassoc_disabled", stale.stderr)
        subprocess.run(command, cwd=d, check=True, env=dict(os.environ, PARE_FP_REASSOC=mode))
        subprocess.run(
            [BIN / "pare-llvm", "compile-ll", "fast.ll", "--verify", "-o", "fast.o"], cwd=d, check=True
        )
        return (d / "fast.ll").read_text()

    def execute(self, mode):
        d = self.work
        ir = d / "loops.ll"
        with patch.dict(os.environ, PARE_FP_REASSOC=mode, PARE_TV_SOLVER="bitwuzla"):
            sites, diag = tv.discover_tv(ir, BIN / "pare-ir", set(fp.ABIS))
        expected = set(fp.ABIS)
        if mode == "0":
            expected -= fp.REDUCTIONS
        else:
            expected -= {"fp:axpy_exact_f32", "fp:axpy_exact_f64"}
        self.assertEqual({s["cert"] for s in sites}, expected, diag)
        ll = self.rewrite(ir, sites, mode)
        if mode == "1":
            self.assertRegex(ll, r" = fadd float %[^,]+, %pare\.res")
            self.assertRegex(ll, r" = fadd double %[^,]+, %pare\.res")
        cfg = ["--cfg", "opt_in"] if mode == "1" else []
        subprocess.run(
            [
                *self.flags,
                *cfg,
                "main.rs",
                "-Clink-arg=fast.o",
                "-Clink-arg=libpare_certs.a",
                "-o",
                "run",
            ],
            cwd=d,
            check=True,
        )
        self.assertEqual(set(archive.audit(d / "run", self.catalog)), expected)
        log = subprocess.check_output(
            ["taskset", "-c", str(min(os.sched_getaffinity(0))), "./run"], cwd=d, text=True
        )
        for line in log.splitlines():
            if line.startswith(("baseline=", "relative_error")):
                print("opt_in=" + mode, line)

    def test_exact_rust(self):
        self.execute("0")

    def test_opt_in_rust(self):
        self.execute("1")

    def test_constant_post_add(self):
        ir = self.work / "seed.ll"
        for name, seed in (("sum_f32", "-0.0"), ("dot_f64", "1.0")):
            ir.write_text(loop(name, seed))
            sites, d = validate(name, ir.read_text(), "1")
            self.assertEqual(len(sites), 1, d)
            self.assertIn("pare.final", self.rewrite(ir, sites, "1"))


def scan_ir(path):
    """Emit proof sites and verifier evidence for one listed Train IR file."""
    from pare_tv.llvm import module

    path = Path(path).resolve()
    roots = (ROOT.parent / "train25_harvest", ROOT.parent / "train50_extra_harvest")
    if path.suffix != ".ll" or not any(path.is_relative_to(root) for root in roots):
        raise ValueError("expected a Train IR path")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    with module(raw):
        pass
    row = dict(file=str(path.relative_to(ROOT.parent)), sha256=digest)
    with tempfile.TemporaryDirectory(dir=ROOT / "target") as tmp:
        plan, output = Path(tmp) / "plan.json", Path(tmp) / "out.ll"
        for mode in ("0", "1"):
            with patch.dict(os.environ, PARE_FP_REASSOC=mode, PARE_TV_SOLVER="bitwuzla"):
                report = json.loads(subprocess.check_output([BIN / "pare-ir", path, "--json"]))
                hints = [h for h in report["findings"] if h["recommended_cert"].startswith("fp:")]
                sites, diag = tv.validate_candidates(raw, hints, emit_plan=True)
                if sites:
                    plan.write_text(
                        json.dumps(dict(schema="pare.llvm.v2", input_sha256=digest, sites=sites))
                    )
                    subprocess.run(
                        [BIN / "pare-llvm", "rewrite-ll", path, "--plan", plan, "-o", output], check=True
                    )
                    with module(output.read_bytes()):
                        pass
                row[mode] = dict(sites=sites, rejections=diag["reasons"], verified=True)
    return row


if __name__ == "__main__":
    if sys.argv[1:2] == ["--scan-files"]:
        # Supply one .ll path per line on stdin, write one JSON object per module.
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(4) as pool:
            for row in pool.map(scan_ir, (s.strip() for s in sys.stdin if s.strip())):
                print(json.dumps(row), flush=True)
    else:
        unittest.main()

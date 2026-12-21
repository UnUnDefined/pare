"""Synthetic LLVM 23 proofs and traps. Real IR is measured separately, read-only."""
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

if __package__:
    from . import pare_bce as bce
else:
    import pare_bce as bce


BOUNDS = "panic_bounds_check"
DIV_ZERO = "panic_const_div_by_zero"
DIV_OVER = "panic_const_div_overflow"
REM_ZERO = "panic_const_rem_by_zero"
REM_OVER = "panic_const_rem_overflow"
PARAMS = "i64 %i, i64 %n, i64 %d, i64 %k, ptr %p, i8 %byte, i1 %flag, i32 %word"
SLICE = """@bytes = private constant [16 x i8] c"0123456789ABCDEF"
@g = internal constant {ptr, i64} {ptr @bytes, i64 16}"""
LENGTH = "%len = load i64, ptr getelementptr inbounds nuw (i8, ptr @g, i64 8)"
MASK = "%idx = and i64 %i, 15"
SHIFT = "%wide = zext i8 %byte to i64\n %idx = lshr i64 %wide, 4"


def branch(cond, *, code="", prefix="", decl="", panic=BOUNDS, before="", after="unreachable",
           flip=False, params=PARAMS):
    t, f = ("bad", "ok") if flip else ("ok", "bad")
    return f"""{decl}
declare void @{panic}()
define void @probe({params}) {{
entry:
 {prefix}
 {code}
 %safe = {cond}
 br i1 %safe, label %{t}, label %{f}
ok:
 ret void
bad:
 {before}
 call void @{panic}()
 {after}
}}
""".encode()


def dominates(expr):
    return f"%gate = {expr}\n br i1 %gate, label %check, label %ok\ncheck:"


def global_check(decl=SLICE, load=LENGTH, index=MASK):
    return branch("icmp ult i64 %idx, %len", code=f"{index}\n {load}", decl=decl)


def division(kind, guard, *, code=""):
    if kind in (DIV_ZERO, REM_ZERO):
        cond = "icmp eq i64 %d, 0"
    else:
        code += """
 %min = icmp eq i64 %i, -9223372036854775808
 %minus = icmp eq i64 %d, -1"""
        cond = "and i1 %min, %minus"
    return branch(cond, code=code, prefix=dominates(guard), panic=kind, flip=True)


def loop(*, index="%iv", length="%len", code="", prefix="", init="0", step="1", limit="%n",
         test="ne", pred="ult", body="", after="", decl="", prebranch=None, precode="",
         escape="", extra_phi="", incoming="", latchcode=""):
    prebranch = prebranch or f"""%go = icmp ult i64 {init}, {limit}
 br i1 %go, label %head, label %exit"""
    return f"""{decl}
declare void @panic_bounds_check()
define void @walk(i64 %n, i64 %len, i64 %dst, i64 %k, ptr %p, i1 %flag) {{
entry:
 {prefix}
 {precode}
 {prebranch}
head:
 %iv = phi i64 [{init}, %entry], [%next, %latch]{incoming}
 {extra_phi}
 {code}
 %safe = icmp {pred} i64 {index}, {length}
 br i1 %safe, label %body, label %bad
body:
 {body}
 br label %latch
latch:
 {latchcode}
 %next = add i64 %iv, {step}
 %more = icmp {test} i64 %next, {limit}
 br i1 %more, label %head, label %exit
bad:
 call void @panic_bounds_check()
 unreachable
exit:
 {escape}
 {after}
 ret void
}}
""".encode()


def assume(cond):
    return {"decl": "declare void @llvm.assume(i1)",
            "prefix": f"%bound = {cond}\n call void @llvm.assume(i1 %bound)"}


def countdown(init="%len"):
    return loop(init=init, index="%prev", code="%prev = sub i64 %iv, 1", step="-1", limit="0",
                prebranch=f"%go = icmp ne i64 {init}, 0\n br i1 %go, label %head, label %exit")


def lockstep(step=1):
    return loop(extra_phi="%j = phi i64 [0, %entry], [%j1, %latch]",
                latchcode=f"%j1 = add i64 %j, {step}", index="%j", length="%n")


def two_latches(unsafe=False):
    second = "br label %head" if unsafe else "br i1 %more, label %head, label %exit"
    return loop(length="%n", incoming=", [%next, %other]").replace(
        b"[%next, %latch]", b"[%next, %first]").replace(
        b"br i1 %more, label %head, label %exit",
        f"""br i1 %flag, label %first, label %other
first:
 br i1 %more, label %head, label %exit
other:
 {second}""".encode())


class Checked(unittest.TestCase):
    def setUp(self):
        # Negative cases must actually return SAT or fail a structural check.
        # Never count a timeout or a disagreement as a successful trap test.
        original = bce.solver.solve

        def checked(mode, expr, checks, limit):
            try:
                return original(mode, expr, checks, limit)
            except bce.Reject as exc:
                self.assertEqual(str(exc), "counterexample")
                raise

        mock = patch.object(bce.solver, "solve", checked)
        mock.start()
        self.addCleanup(mock.stop)

    def plan(self, raw, version=True):
        plan = bce.discover_bce_bytes(raw, allow_version_loop=version)
        self.assertEqual(plan["schema"], "pare.bce.v1")
        self.assertEqual(plan["input_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(json.loads(json.dumps(plan)), plan)
        stats = plan["stats"]
        self.assertGreater(stats["total_checks"], 0, plan)
        self.assertEqual(stats["total_checks"], stats["eliminated"] +
                         stats["versioned_checks"] + stats["rejected"])
        for s in plan["sites"]:
            proof = s["proof"]
            self.assertEqual(proof["status"], "proved_unsat")
            self.assertRegex(proof["formula_sha256"], r"^[0-9a-f]{64}$")
            self.assertGreaterEqual(proof["z3_ms"], 0)
            mode = bce.solver.mode()
            expected_solvers = (("bitwuzla+z3",) if mode == "auto"
                                else ("bitwuzla", "z3") if mode == "portfolio"
                                else (mode,))
            self.assertIn(proof["solver"], expected_solvers)
        return plan


class Direct(Checked):
    def proved(self, raw, reason=None, kind=BOUNDS):
        plan = self.plan(raw, False)
        self.assertEqual(plan["stats"]["eliminated"], 1, plan)
        site, = plan["sites"]
        self.assertEqual(set(site), {"kind", "function", "block", "keep_block", "drop_block",
                                     "panic_kind", "check_reason", "proof"})
        self.assertEqual(site["kind"], "eliminate")
        self.assertEqual(site["panic_kind"], kind)
        self.assertEqual(site["drop_block"], "bad")
        if reason:
            self.assertEqual(site["check_reason"], reason)

    def test_dominant(self):
        self.proved(branch("icmp ult i64 %i, %n", prefix=dominates("icmp ugt i64 %n, %i")),
                    "dom_guard")

    def test_guarded_successor(self):
        self.proved(branch("icmp ult i64 %i, %n", prefix="""
 %x = add i64 %i, 1
 %a = icmp ult i64 %x, %n
 %b = icmp ne i64 %i, -1
 """ + dominates("and i1 %a, %b")))

    def test_same_block_assume(self):
        self.proved(branch("icmp ult i64 %i, %n", **assume("icmp ult i64 %i, %n")))

    def test_bundled_assume(self):
        self.proved(branch("icmp eq i64 %i, %i", decl="declare void @llvm.assume(i1)",
                           before='call void @llvm.assume(i1 true) [ "nonnull"(ptr %p) ]'))

    def test_ancestor_assume(self):
        self.proved(branch("icmp ult i64 %i, %n", code="br label %next\nnext:",
                           **assume("icmp ult i64 %i, %n")))

    def test_switch_case(self):
        self.proved(branch("icmp ult i64 %i, 8", prefix="""
 switch i64 %i, label %ok [i64 7, label %check]
check:"""))

    def test_switch_shared(self):
        self.proved(branch("icmp ult i64 %i, 8", prefix="""
 switch i64 %i, label %ok [i64 5, label %check i64 7, label %check]
check:"""))

    def test_switch_default(self):
        self.proved(branch("icmp ugt i64 %i, 1", prefix="""
 switch i64 %i, label %check [i64 0, label %ok i64 1, label %ok]
check:"""))

    def test_loop_entry_edge(self):
        self.proved(loop(index="%k", prebranch="""%gate = icmp ult i64 %k, %len
 br i1 %gate, label %head, label %exit"""), "dom_guard")

    def test_bitmask(self):
        self.proved(branch("icmp ult i64 %idx, 16", code=MASK), "bitmask")

    def test_zext(self):
        self.proved(branch("icmp ult i64 %idx, 256", code="%idx = zext i8 %byte to i64"))

    def test_lshr(self):
        self.proved(branch("icmp ult i64 %idx, 16", code=SHIFT))

    def test_remainder(self):
        self.proved(branch("icmp ult i64 %idx, 16", code="%idx = urem i64 %i, 16"))

    def test_unsigned_division(self):
        self.proved(branch("icmp ule i8 %idx, 85", code="%idx = udiv i8 %byte, 3"))

    def test_guarded_division(self):
        self.proved(branch("icmp ule i8 %idx, %byte", prefix=dominates("icmp ne i8 %byte, 0"),
                           code="%idx = udiv i8 %byte, %byte"))

    def test_signed_division(self):
        self.proved(branch("icmp sge i8 %idx, -42", code="%idx = sdiv i8 %byte, 3"))

    def test_signed_remainder(self):
        self.proved(branch("icmp slt i8 %idx, 5", code="%idx = srem i8 %byte, 5"))

    def test_safe_variable_shift(self):
        self.proved(branch("icmp ne i64 %idx, 0", prefix=dominates("icmp ult i64 %i, 64"),
                           code="%idx = shl i64 1, %i"))

    def test_ashr_sext(self):
        self.proved(branch("icmp sle i64 %idx, 7", code="""
 %x = ashr i8 %byte, 4
 %idx = sext i8 %x to i64"""))

    def test_masked_slice_length(self):
        self.proved(global_check(), "const_global")

    def test_shifted_slice_length(self):
        self.proved(global_check(index=SHIFT), "const_global")

    def test_instruction_gep(self):
        self.proved(global_check(load="""
 %addr = getelementptr {ptr, i64}, ptr @g, i64 0, i32 1
 %len = load i64, ptr %addr"""), "const_global")

    def test_strong_external(self):
        self.proved(global_check("@g = constant i64 16", "%len = load i64, ptr @g"), "const_global")

    def test_array_offset(self):
        self.proved(global_check("@g = private constant [3 x i32] [i32 0, i32 0, i32 16]",
                    "%ptr = getelementptr [3 x i32], ptr @g, i32 0, i32 2\n"
                    "%v = load i32, ptr %ptr\n %len = zext i32 %v to i64"), "const_global")

    def test_nested_zero_initializer(self):
        self.proved(branch("icmp eq i16 %v, 0", decl="@g = private constant {[4 x i16]} zeroinitializer",
                           code="%v = load i16, ptr getelementptr (i8, ptr @g, i32 4)"), "const_global")

    def test_byte_order(self):
        self.proved(branch("icmp eq i16 %v, 513", decl='@g = constant [2 x i8] c"\\01\\02"',
                           code="%v = load i16, ptr @g, align 1"), "const_global")

    def test_divisor_guard(self):
        self.proved(division(DIV_ZERO, "icmp ne i64 %d, 0"), kind=DIV_ZERO)

    def test_odd_divisor(self):
        for kind in (DIV_ZERO, REM_ZERO):
            with self.subTest(kind=kind):
                self.proved(branch("icmp eq i64 %x, 0", code="%x = or i64 %d, 1", flip=True,
                                   panic=kind), kind=kind)

    def test_div_overflow(self):
        self.proved(division(DIV_OVER, "icmp ne i64 %d, -1"), kind=DIV_OVER)

    def test_rem_overflow(self):
        self.proved(division(REM_OVER, "icmp sgt i64 %d, 0"), kind=REM_OVER)

    def test_slice_helpers(self):
        for name in bce.PANICS[1:4]:
            with self.subTest(name=name):
                self.proved(branch("icmp eq i64 %i, %i", panic=name), kind=name)

    def test_select_trunc(self):
        self.proved(branch("icmp ult i8 %index, 16", code="""
 %low = trunc i64 %i to i8
 %small = and i8 %low, 15
 %index = select i1 %flag, i8 %small, i8 0"""))

    def test_known_fields(self):
        self.proved(branch("icmp eq i64 %x, 14", code="""
 %agg = insertvalue { i64, i1 } poison, i64 14, 0
 %x = extractvalue { i64, i1 } %agg, 0"""))

    def test_constant_aggregate(self):
        self.proved(branch("icmp eq i64 %x, 14",
                           code="%x = extractvalue {i64, i1} {i64 14, i1 true}, 0"))

    def test_overflow(self):
        for op, pred in [("uadd", "ult"), ("usub", "ugt")]:
            with self.subTest(op=op):
                self.proved(branch("icmp eq i1 %ov, %wrap", decl=f"""
declare {{i64,i1}} @llvm.{op}.with.overflow.i64(i64, i64)""", code=f"""
 %pair = call {{i64,i1}} @llvm.{op}.with.overflow.i64(i64 %i, i64 %n)
 %res = extractvalue {{i64,i1}} %pair, 0
 %ov = extractvalue {{i64,i1}} %pair, 1
 %wrap = icmp {pred} i64 %res, %i"""))

    def test_min_max_saturating(self):
        for name, pred in [("umax", "uge"), ("umin", "ule"), ("smax", "sge"), ("smin", "sle"),
                           ("uadd.sat", "uge"), ("usub.sat", "ule")]:
            with self.subTest(op=name):
                self.proved(branch(f"icmp {pred} i8 %x, %byte", decl=f"""
declare i8 @llvm.{name}.i8(i8, i8)""", code=f"%x = call i8 @llvm.{name}.i8(i8 %byte, i8 10)"))

    def test_counts(self):
        for op in ("cttz", "ctlz", "ctpop"):
            with self.subTest(op=op):
                flag = "" if op == "ctpop" else ", i1 false"
                arg = "" if op == "ctpop" else ", i1 immarg"
                self.proved(branch("icmp ule i8 %x, 8", decl=f"declare i8 @llvm.{op}.i8(i8{arg})",
                                   code=f"%x = call i8 @llvm.{op}.i8(i8 %byte{flag})"))

    def test_induction(self):
        self.proved(loop(**assume("icmp ule i64 %n, %len")), "inductive")

    def test_countdown(self):
        self.proved(countdown(), "inductive")

    def test_stride_two(self):
        self.proved(loop(step="2", test="ult", **assume("icmp ule i64 %n, %len")), "inductive")

    def test_invariant_step(self):
        self.proved(loop(step="%k", test="ult", length="%n"), "inductive")

    def test_lockstep(self):
        self.proved(lockstep(), "inductive")

    def test_all_latches(self):
        self.proved(two_latches(), "inductive")


COPY = """%second = icmp ult i64 %iv, %dst
 br i1 %second, label %write, label %bad
write:
 store i64 %iv, ptr %p"""


class Version(Checked):
    def version(self, raw, checks=1):
        plan = self.plan(raw)
        self.assertEqual(plan["stats"]["versioned_loops"], 1, plan)
        self.assertEqual(plan["stats"]["versioned_checks"], checks)
        site, = [s for s in plan["sites"] if s["kind"] == "version_loop"]
        self.assertEqual(set(site), {"kind", "function", "header", "preheader", "blocks",
                                     "guard", "eliminations", "proof"})
        self.assertEqual(site["header"], site["blocks"][0])
        self.assertEqual(site["preheader"], "entry")
        self.assertEqual(len(site["eliminations"]), checks)
        for c in site["eliminations"]:
            self.assertEqual(set(c), {"block", "keep_block", "drop_block", "panic_kind"})
            self.assertIn(c["block"], site["blocks"])
        return site["guard"]

    def test_copy(self):
        guard = self.version(loop(body=COPY), 2)
        self.assertEqual(guard["op"], "and")
        self.assertEqual(guard["args"], [
            {"op": "icmp", "pred": "ule", "ty": "i64",
             "lhs": {"op": "ssa", "name": "%n", "ty": "i64"},
             "rhs": {"op": "ssa", "name": name, "ty": "i64"}}
            for name in ("%len", "%dst")])

    def test_offset(self):
        self.version(loop(index="%x", code="%x = add i64 %iv, 7"))

    def test_base(self):
        self.version(loop(index="%x", code="%x = add i64 %k, %iv"))

    def test_negative(self):
        guard = self.version(loop(index="%x", init="2", code="%x = sub i64 %iv, 2"))
        self.assertIn('"sub"', json.dumps(guard))

    def test_signed_literal(self):
        self.version(loop(index="%x", init="2", code="%x = add i64 %iv, -2"))

    def test_stride(self):
        guard = self.version(loop(index="%x", code="%s = mul i64 %iv, 4\n %x = add i64 %s, 3"))
        self.assertIn('"udiv"', json.dumps(guard))

    def test_non_power_stride(self):
        raw = loop(index="%x", code="%s = mul i64 %iv, 3\n %x = add i64 %s, 2")
        self.version(raw.replace(b"i64", b"i16"))

    def test_small_integer_guards(self):
        for ty in (b"i8", b"i16", b"i32"):
            with self.subTest(ty=ty):
                guard = self.version(loop().replace(b"i64", ty))
                self.assertEqual(guard["ty"], ty.decode())

    def test_invariant(self):
        guard = self.version(loop(index="%k"))
        self.assertEqual((guard["pred"], guard["lhs"]["name"]), ("ult", "%k"))

    def test_invariant_no_iv(self):
        self.version(loop(index="%k", step="0"))

    def test_conditional_body(self):
        self.version(loop(body="""br i1 %flag, label %yes, label %join
yes:
 store i64 %iv, ptr %p
 br label %join
join:"""))

    def test_unconditional_variable_limit(self):
        self.version(loop(prebranch="br label %head"))

    def test_unconditional_preheader(self):
        self.version(loop(prebranch="br label %head", test="ult", limit="32"))

    def test_entry_value(self):
        guard = self.version(loop(precode="%bound = load i64, ptr %p", length="%bound"))
        self.assertEqual(guard["rhs"]["name"], "%bound")

    def test_numbered_value(self):
        guard = self.version(loop().replace(b"%len", b"%0"))
        self.assertEqual(guard["rhs"]["name"], "%0")

    def test_exit_phi(self):
        self.version(loop(escape="%x = phi i64 [0, %entry], [%iv, %latch]",
                          after="store i64 %x, ptr %p"))

    def test_countdown(self):
        self.version(countdown("%n"))

    def test_reversed_comparison(self):
        self.version(loop().replace(b"ult i64 %iv, %len", b"ugt i64 %len, %iv"))

    def test_equality_exit(self):
        self.version(loop(pred="ne"))

    def test_bad_second_guard(self):
        def incomplete(engine, check):
            n, length = map(engine.guard.leaf, engine.m.fn.params[:2])
            yield [bce.cmp("ule", n, length)]

        with patch.object(bce.Induction, "proposals", incomplete):
            plan = self.plan(loop(body=COPY))
            site, = plan["sites"]
            # A proof for the first check cannot certify the second one.
            self.assertEqual([c["block"] for c in site["eliminations"]], ["head"])

    def test_direct_takes_priority(self):
        raw = loop(length="%n", body=COPY)
        plan = self.plan(raw)
        self.assertEqual([s["kind"] for s in plan["sites"]], ["eliminate", "version_loop"])
        self.assertEqual(plan["sites"][0]["block"], "head")
        self.assertEqual([x["block"] for x in plan["sites"][1]["eliminations"]], ["body"])

    def test_no_duplicate_atoms(self):
        raw = loop(body=COPY.replace("%dst", "%len"))
        plan = self.plan(raw)
        self.assertEqual(plan["stats"]["eliminated"], 1)
        self.assertEqual(plan["stats"]["versioned_checks"], 1)
        self.assertEqual(plan["sites"][-1]["guard"]["op"], "icmp")


class Profitability(Checked):
    def filtered(self, raw, reason):
        strict = self.plan(raw)
        self.assertEqual(strict["sites"], [])
        self.assertIn(reason, [d["reason"] for d in strict["diagnostics"]])
        full = bce.discover_bce(raw, strict_profitability=False)
        self.assertEqual(full["stats"]["versioned_loops"], 1)

    def test_call(self):
        self.filtered(loop(decl="declare void @visit()", body="call void @visit()"), "loop_call")

    def test_intrinsic(self):
        raw = loop(decl="declare i64 @llvm.ctpop.i64(i64)",
                   body="%bits = call i64 @llvm.ctpop.i64(i64 %iv)")
        self.assertEqual(self.plan(raw)["stats"]["versioned_loops"], 1)

    def test_state_machine(self):
        raw = loop(body="""store i64 %iv, ptr %p
 switch i64 %iv, label %exit [i64 1, label %again i64 2, label %again]
again:""")
        self.filtered(raw, "version_state_machine")

    def test_scalar_cursor(self):
        raw = loop(body="""%item = load i8, ptr %p
 %stop = icmp eq i8 %item, 10
 br i1 %stop, label %exit, label %advance
advance:
 store i64 %iv, ptr %p""")
        self.filtered(raw, "version_state_machine")

    def test_instruction_cap(self):
        self.filtered(loop(body="store i64 %iv, ptr %p\n" * 45), "version_size")

    def test_block_cap(self):
        self.filtered(loop(body="".join(f"br label %b{i}\nb{i}:\n" for i in range(4))),
                      "version_size")

    def test_three_proved_checks(self):
        third = COPY.replace("%second", "%third").replace("%dst", "%k").replace("write", "third_ok")
        raw = loop(body=COPY + "\n " + third + "\n" + "store i64 %iv, ptr %p\n" * 45)
        self.assertEqual(self.plan(raw)["stats"]["versioned_checks"], 3)

    def test_function_budget(self):
        import re
        raw = loop().decode()
        prefix, body = raw.split("entry:")
        parts = [prefix, "entry: br label %entry0\n"]
        for i in range(5):
            region = re.sub(r"\b(entry|head|body|latch|iv|go|safe|bad|more|next|exit)\b",
                            lambda m: m[0] + str(i), "entry:" + body)
            parts.append(region if i == 4 else region.split("ret void")[0] + f"br label %entry{i+1}\n")
        raw = "".join(parts).encode()
        self.assertEqual(self.plan(raw)["stats"]["versioned_loops"], 4)
        self.assertEqual(bce.discover_bce(raw, strict_profitability=False)["stats"]["versioned_loops"], 5)


class Nounwind(Checked):
    def check(self, raw, expected):
        plan = self.plan(raw)
        self.assertEqual(plan["stats"]["nounwind_functions"], expected)
        self.assertEqual(plan["stats"]["newly_nounwind_functions"], len(expected))

    def test_clean(self):
        self.check(global_check(), ["probe"])
        self.check(loop(length="%n"), ["walk"])

    def test_guarded_fallback(self):
        self.check(loop(), [])

    def test_call(self):
        for decl, site, result in [("", "", []), (" nounwind", "", ["probe"]),
                                   ("", " nounwind", ["probe"])]:
            self.check(branch("icmp eq i64 %i, %i", decl="declare void @work()" + decl,
                              code="call void @work()" + site), result)

    def test_already_nounwind(self):
        self.check(global_check().replace(b") {\nentry:", b") nounwind {\nentry:"), [])

    def test_live_nounwind_panic(self):
        self.check(branch("icmp eq i64 %i, %i",
                          decl="declare void @slice_end_index_len_fail() nounwind",
                          code="call void @slice_end_index_len_fail()"), [])

    def test_shared_panic(self):
        self.check(branch("icmp eq i64 %i, %i", prefix="""br i1 %flag, label %check, label %bad
check:"""), [])

    def test_unrelated_invoke(self):
        self.check(invoke_loop().replace(b"%iv, %len", b"%iv, %n"), [])


def invoke_panic():
    return b"""declare i32 @personality(...)
declare void @panic_bounds_check()
define void @probe() personality ptr @personality {
entry:
 br i1 true, label %ok, label %bad
ok:
 ret void
bad:
 invoke void @panic_bounds_check() to label %dead unwind label %cleanup
dead:
 unreachable
cleanup:
 %lp = landingpad {ptr, i32} cleanup
 resume {ptr, i32} %lp
}"""


def invoke_loop():
    return loop(decl="declare i32 @personality(...)\ndeclare void @work()",
                body="""invoke void @work() to label %normal unwind label %cleanup
cleanup:
 %lp = landingpad {ptr, i32} cleanup
 resume {ptr, i32} %lp
normal:""").replace(b"i1 %flag) {", b"i1 %flag) personality ptr @personality {")


def multi_entry():
    return loop(prebranch="""br i1 %flag, label %head, label %other
other:
 br label %head""", incoming=", [0, %other]")


def duplicate_entry():
    return loop(prebranch="br i1 %flag, label %head, label %head", incoming=", [0, %entry]")


def switch_entry():
    return loop(prebranch="switch i64 %n, label %head [i64 0, label %exit]")


def invariant_load(mutation):
    return loop(code="%live = load i64, ptr %p", length="%live", body=mutation,
                decl="declare void @mutate(ptr)")


class Traps(Checked):
    def reject(self, raw, *, version=False, reason=None):
        plan = self.plan(raw, version)
        self.assertEqual(plan["sites"], [], plan)
        self.assertEqual(plan["stats"]["total_checks"], plan["stats"]["rejected"])
        for d in plan["diagnostics"]:
            self.assertIn(d["reason"], {"counterexample", "unclean_panic_edge", "no_version_guard",
                          "non_lcssa", "loop_instruction", "loop_terminator", "loop_call",
                          "unsafe_clone", "loop_size", "short_loop", "address_taken", "no_inductive_proof",
                          "undef_or_poison"})
        if reason:
            self.assertIn(reason, [d["reason"] for d in plan["diagnostics"]])

    def test_inclusive_guard(self):
        self.reject(branch("icmp ult i64 %i, %n", prefix=dominates("icmp ule i64 %i, %n")))

    def test_len_plus_one(self):
        self.reject(loop(**assume("icmp ule i64 %n, %len1")).replace(
            b"entry:", b"entry: %len1 = add i64 %len, 1"))

    def test_limit_plus_one(self):
        self.reject(loop(limit="%end", precode="%end = add i64 %len, 1"), version=True)

    def test_wrapped_successor(self):
        self.reject(branch("icmp ult i64 %i, %n", prefix="%j = add i64 %i, 1\n" +
                           dominates("icmp ult i64 %j, %n")))

    def test_wrapped_nuw(self):
        self.reject(branch("icmp ugt i64 %j, %i", code="%j = add nuw nsw i64 %i, 1"))

    def test_wrapped_base(self):
        self.reject(loop(index="%x", code="%x = add i64 %iv, %k", **assume(
            "icmp ule i64 %end, %len")).replace(b"entry:", b"entry: %end = add i64 %n, %k"))

    def test_wrapped_stride(self):
        self.reject(loop(index="%x", code="%x = mul i64 %iv, 4", **assume(
            "icmp ule i64 %end, %len")).replace(b"entry:", b"entry: %end = mul i64 %n, 4"))

    def test_odd_limit(self):
        self.reject(loop(step="2", limit="9", length="9"), version=True)

    def test_missing_entry_guard(self):
        self.reject(loop(prebranch="br label %head", length="%n"))

    def test_countdown_pre_decrement(self):
        self.reject(loop(init="%len", limit="0", step="-1", prebranch="""
 %go = icmp ne i64 %len, 0
 br i1 %go, label %head, label %exit"""), version=True)

    def test_underflow_at_start(self):
        self.reject(loop(index="%x", code="%x = sub i64 %iv, 2"), version=True)

    def test_offset_out_of_range(self):
        self.reject(loop(index="%x", code="%x = add i64 %iv, 1", length="%n"), version=True)

    def test_different_strides(self):
        self.reject(lockstep(2), version=True)

    def test_unguarded_latch(self):
        self.reject(two_latches(unsafe=True), version=True)

    def test_signed_less_than(self):
        self.reject(branch("icmp ult i64 %i, %n", prefix=dominates("icmp slt i64 %i, %n")))

    def test_signed_extension(self):
        self.reject(branch("icmp ult i64 %x, 32", prefix=dominates("icmp slt i32 %word, 32"),
                           code="%x = sext i32 %word to i64"))

    def test_samesign(self):
        self.reject(branch("icmp ult i64 %i, %n", prefix=dominates("icmp samesign slt i64 %i, %n")))

    def test_div_minus_one(self):
        self.reject(division(DIV_OVER, "icmp ne i64 %d, 0"))

    def test_rem_minus_one(self):
        self.reject(division(REM_OVER, "icmp ne i64 %d, 0"))

    def test_zero_not_excluded(self):
        self.reject(division(DIV_ZERO, "icmp ne i64 %d, -1"))

    def test_truncated_divisor(self):
        self.reject(branch("icmp ne i8 %v, 0", code="%v = trunc i64 %d to i8",
                           prefix=dominates("icmp ne i64 %d, 0"), panic=REM_ZERO))

    def test_unguarded_udiv(self):
        self.reject(branch("icmp eq i64 %r, 1", code="%r = udiv i64 %i, %i"))

    def test_unguarded_urem(self):
        self.reject(branch("icmp eq i64 %r, 0", code="%r = urem i64 %i, %i"))

    def test_signed_min_remainder(self):
        self.reject(branch("icmp eq i64 %r, 0", code="%r = srem i64 %i, -1"))

    def test_signed_min_division(self):
        self.reject(branch("icmp eq i8 %r, %neg", code="%r = sdiv i8 %byte, -1\n"
                           "%neg = sub i8 0, %byte"))

    def test_overshift(self):
        self.reject(branch("icmp eq i64 %r, 0", code="%r = lshr i64 %i, 64"))

    def test_unbounded_variable_shift(self):
        self.reject(branch("icmp eq i64 %r, 0", code="%r = shl i64 0, %i"))

    def test_cttz_zero_poison(self):
        self.reject(branch("icmp ule i8 %r, 8", code="%r = call i8 @llvm.cttz.i8(i8 %byte, i1 true)",
                           decl="declare i8 @llvm.cttz.i8(i8, i1 immarg)"))

    def test_freeze_poison(self):
        self.reject(branch("icmp eq i64 %r, 0", code="%r = freeze i64 poison"))

    def test_diamond(self):
        self.reject(branch("icmp ult i64 %i, %n", prefix="""
 br i1 %flag, label %left, label %join
left:
 %g = icmp ult i64 %i, %n
 br i1 %g, label %join, label %ok
join:"""))

    def test_diamond_assume(self):
        self.reject(branch("icmp ult i64 %i, %n", decl="declare void @llvm.assume(i1)", prefix="""
 br i1 %flag, label %left, label %join
left:
 %g = icmp ult i64 %i, %n
 call void @llvm.assume(i1 %g)
 br label %join
join:"""))

    def test_late_assume(self):
        self.reject(branch("icmp ult i64 %i, %n", decl="declare void @llvm.assume(i1)",
                           before="call void @llvm.assume(i1 %safe)"))

    def test_parallel_switch(self):
        self.reject(branch("icmp eq i64 %i, 1", prefix="""
 switch i64 %i, label %ok [i64 1, label %join i64 2, label %join]
join:"""))

    def test_shared_default(self):
        self.reject(branch("icmp ne i64 %i, 1", prefix="""
 switch i64 %i, label %join [i64 1, label %join i64 2, label %ok]
join:"""))

    def test_two_loads(self):
        self.reject(branch("icmp eq i64 %x, %y", code="""
 %x = load i64, ptr %p
 %y = load i64, ptr %p"""))

    def test_store_reload(self):
        self.reject(branch("icmp eq i64 %x, %y", code="""
 %x = load i64, ptr %p
 store i64 0, ptr %p
 %y = load i64, ptr %p"""))

    def test_call_reload(self):
        self.reject(branch("icmp eq i64 %x, %y", decl="declare void @mutate(ptr)", code="""
 %x = load i64, ptr %p
 call void @mutate(ptr %p)
 %y = load i64, ptr %p"""))

    def test_mutable_global(self):
        self.reject(global_check(SLICE.replace("internal constant", "internal global")))

    def test_weak_global(self):
        self.reject(global_check(SLICE.replace("internal", "weak")))

    def test_linkonce_global(self):
        self.reject(global_check(SLICE.replace("internal", "linkonce_odr")))

    def test_available_externally(self):
        self.reject(global_check(SLICE.replace("internal", "available_externally")))

    def test_externally_initialized(self):
        self.reject(global_check(SLICE.replace("internal", "internal externally_initialized")))

    def test_missing_initializer(self):
        self.reject(global_check("@g = external constant {ptr, i64}"))

    def test_volatile_global(self):
        self.reject(global_check(load=LENGTH.replace("load", "load volatile")))

    def test_atomic_global(self):
        self.reject(global_check(load=LENGTH.replace("load", "load atomic") + " monotonic, align 8"))

    def test_relocation(self):
        self.reject(branch("icmp eq i64 %v, 0", decl=SLICE, code="%v = load i64, ptr @g"))

    def test_padding(self):
        self.reject(branch("icmp eq i8 %v, 0", decl="@g = constant {i8,i64} zeroinitializer",
                           code="%v = load i8, ptr getelementptr (i8, ptr @g, i64 1)"))

    def test_oob_global(self):
        self.reject(global_check(load=LENGTH.replace("i64 8", "i64 16")))

    def test_undefined_field(self):
        self.reject(global_check(SLICE.replace("i64 16", "i64 undef")))

    def test_variable_gep(self):
        self.reject(global_check(load="%addr = getelementptr i8, ptr @g, i64 %i\n"
                                 "%len = load i64, ptr %addr"))

    def dirty(self, before="", **kwargs):
        self.reject(branch("icmp eq i64 %i, %i", before=before, **kwargs),
                    reason="unclean_panic_edge")

    def test_store_before_panic(self):
        self.dirty("store i64 0, ptr %p")

    def test_call_before_panic(self):
        self.dirty("call void @effect()", decl="declare void @effect()")

    def test_atomicrmw_before_panic(self):
        self.dirty("%a = atomicrmw add ptr %p, i64 1 seq_cst")

    def test_cmpxchg_before_panic(self):
        self.dirty("%a = cmpxchg ptr %p, i64 0, i64 1 seq_cst monotonic")

    def test_volatile_before_panic(self):
        self.dirty("%a = load volatile i64, ptr %p")

    def test_fence_before_panic(self):
        self.dirty("fence seq_cst")

    def test_call_after_panic(self):
        self.dirty(after="call void @effect()\n unreachable", decl="declare void @effect()")

    def test_return_after_panic(self):
        self.dirty(after="ret void")

    def test_branch_after_panic(self):
        self.dirty(after="br label %ok")

    def test_unwinding_panic(self):
        self.reject(invoke_panic(), reason="unclean_panic_edge")

    def test_both_panic(self):
        self.reject(branch("icmp eq i64 %i, %i").replace(
            b"ok:\n ret void", b"ok:\n call void @panic_bounds_check()\n unreachable"))

    def test_nonpanic(self):
        plan = bce.discover_bce(branch("icmp eq i64 %i, %i", panic="report_error"))
        self.assertEqual((plan["sites"], plan["diagnostics"], plan["stats"]["total_checks"]),
                         ([], [], 0))

    def test_same_successor(self):
        plan = bce.discover_bce(branch("icmp eq i64 %i, %i").replace(b"label %ok", b"label %bad"))
        self.assertEqual((plan["sites"], plan["diagnostics"]), ([], []))

    def test_mutated_loop_length(self):
        self.reject(invariant_load("store i64 0, ptr %p"), version=True)

    def test_called_mutator(self):
        self.reject(invariant_load("call void @mutate(ptr %p)"), version=True)

    def test_variant_guard(self):
        self.reject(loop(code="%idx = load i64, ptr %p", index="%idx"), version=True)

    def test_phi_bound(self):
        self.reject(loop(extra_phi="%l = phi i64 [%len, %entry], [0, %latch]", length="%l"),
                    version=True)

    def test_variant_offset(self):
        self.reject(loop(code="%k2 = load i64, ptr %p\n %x = add i64 %iv, %k2", index="%x"),
                    version=True)

    def test_non_lcssa(self):
        self.reject(loop(prebranch="br label %head", limit="10", after="store i64 %iv, ptr %p"),
                    version=True, reason="non_lcssa")

    def test_alloca(self):
        self.reject(loop(body="%tmp = alloca i64"), version=True, reason="loop_instruction")

    def test_invoke(self):
        self.reject(invoke_loop(), version=True, reason="loop_terminator")

    def test_multiple_entries(self):
        self.reject(multi_entry(), version=True)

    def test_duplicate_entry(self):
        self.reject(duplicate_entry(), version=True)

    def test_switch_preheader(self):
        self.reject(switch_entry(), version=True)

    def test_asm(self):
        self.reject(loop(body='call void asm sideeffect "", ""()'), version=True, reason="loop_call")

    def test_noduplicate(self):
        self.reject(loop(body="call void @work()", decl="declare void @work() noduplicate"),
                    version=True, reason="unsafe_clone")

    def test_short_loop(self):
        self.reject(loop(limit="3"), version=True, reason="short_loop")

    def test_computed_short_loop(self):
        self.reject(loop(limit="%count", precode="%count = add i64 1, 2"),
                    version=True, reason="short_loop")

    def test_long_body(self):
        self.reject(loop(body="store i64 %iv, ptr %p\n" * 160), version=True, reason="loop_size")

    def test_long_loop(self):
        self.reject(loop(body="".join(f"br label %b{i}\nb{i}:\n" for i in range(16))),
                    version=True, reason="loop_size")

    def test_address_taken(self):
        self.reject(loop(decl="@addr = global ptr blockaddress(@walk, %head)"), version=True,
                    reason="address_taken")

    def test_forged_guard(self):
        # Proposal search is untrusted. Even a structurally valid, always
        # true guard must go through the combined counterexample query.
        def forged(engine, check):
            yield [dict(op="const_bool", val=True)]

        with patch.object(bce.Induction, "proposals", forged):
            self.reject(loop(), version=True, reason="no_version_guard")

    def test_forged_offset_guard(self):
        def forged(engine, check):
            params = engine.m.fn.params
            n, length, _, base = map(engine.guard.leaf, params[:4])
            yield [bce.cmp("ule", bce.binary("add", base, n), length)]

        with patch.object(bce.Induction, "proposals", forged):
            self.reject(loop(index="%x", code="%x = add i64 %k, %iv"),
                        version=True, reason="no_version_guard")


class Interface(unittest.TestCase):
    def test_path_and_bytes(self):
        raw = branch("icmp eq i64 %i, %i")
        direct = bce.discover_bce(raw)
        with patch.object(Path, "read_bytes", return_value=raw) as read:
            for arg in ("input.ll", Path("input.ll")):
                plan = bce.discover_bce(arg)
                self.assertEqual(plan["input_sha256"], direct["input_sha256"])
                self.assertEqual(plan["sites"][0]["proof"]["formula_sha256"],
                                 direct["sites"][0]["proof"]["formula_sha256"])
            self.assertEqual(read.call_count, 2)

    def test_invalid_ir(self):
        plan = bce.discover_bce(b"define void @bad(")
        self.assertEqual(plan["sites"], [])
        self.assertEqual(plan["diagnostics"], [{"reason": "invalid_ir"}])

    def test_invalid_ssa(self):
        plan = bce.discover_bce(loop().replace(b"[0, %entry]", b"[0, %bad]"))
        self.assertEqual(plan["sites"], [])
        self.assertEqual(plan["diagnostics"][0]["reason"], "invalid_ssa")

    def test_wrong_endian(self):
        plan = bce.discover_bce(b'target datalayout = "E-i64:64"\n' + global_check())
        self.assertEqual(plan["sites"], [])
        self.assertEqual(plan["diagnostics"][0]["reason"], "data_layout")

    def test_budget(self):
        self.assertEqual(bce.discover_bce(global_check(), timeout_ms=0)["sites"], [])
        self.assertEqual(bce.discover_bce(global_check(), max_sites=0)["sites"], [])
        plan = bce.discover_bce(loop(length="%n", body=COPY), max_sites=1)
        self.assertEqual([s["kind"] for s in plan["sites"]], ["eliminate"])

    def test_solver_failure(self):
        for failure in ("solver_unknown_or_timeout", "solver_disagreement"):
            with patch.object(bce.solver, "solve", side_effect=bce.Reject(failure)):
                plan = bce.discover_bce(loop())
                self.assertEqual(plan["sites"], [])
                self.assertEqual(plan["diagnostics"][0]["reason"], failure)

    def test_induction_timeout_requires_new_proof(self):
        original = bce.Induction.prove

        def miss(engine, checks, guard=None):
            if guard is None:
                raise bce.Reject("solver_unknown_or_timeout")
            return original(engine, checks, guard)

        with patch.object(bce.Induction, "prove", miss):
            raw = loop()
            self.assertEqual(bce.discover_bce(raw, allow_version_loop=False)["sites"], [])
            site, = bce.discover_bce(raw)["sites"]
            self.assertEqual(site["kind"], "version_loop")
            self.assertEqual(site["proof"]["status"], "proved_unsat")
            self.assertEqual(bce.discover_bce(loop(step="2", limit="9", length="9"))["sites"], [])

    def test_cli(self):
        import io
        import sys
        args = ["pare_bce.py", "in.ll", "-o", "out.json", "--no-version-loop", "--stats"]
        with (patch.object(sys, "argv", args), patch.object(sys, "stderr", io.StringIO()) as log,
              patch.object(Path, "read_bytes", return_value=loop()),
              patch.object(Path, "write_text") as write):
            bce.main()
            plan = json.loads(write.call_args.args[0])
            self.assertEqual(plan["sites"], [])
            self.assertEqual(plan["stats"], json.loads(log.getvalue()))

    def test_guard_operators(self):
        t = "i8"
        x, y = bce.literal(17, t), bce.literal(4, t)
        g = bce.Guard(None, bce.Loop("head", "pre", [], []))
        cond = dict(op="not", arg=bce.cmp("ult", x, y))
        sel = dict(op="select", ty=t, cond=cond, t=x, f=y)
        wide = dict(op="zext", ty="i32", arg=sel)
        narrow = dict(op="trunc", ty=t, arg=wide)
        expr = dict(op="or", args=[dict(op="const_bool", val=False),
                                    bce.cmp("eq", narrow, x)])
        self.assertTrue(bce.z.is_true(bce.z.simplify(g.evaluate(expr))))
        for op, n in [("udiv", 0), ("shl", 8), ("lshr", 9)]:
            with self.assertRaises(bce.Reject):
                g.evaluate(bce.binary(op, x, bce.literal(n, t)))
        with self.assertRaises(bce.Reject):
            bce.conjunction([bce.cmp("eq", x, bce.literal(i, t)) for i in range(13)])

    def test_edge_dominance_against_deletion(self):
        # Cross-check the optimized first-entry criterion against literal
        # edge deletion on diamonds, parallel edges, and cyclic CFGs.
        from collections import defaultdict
        from types import SimpleNamespace
        import random
        rng = random.Random(71)
        for _ in range(150):
            labels = list(range(rng.randrange(3, 12)))
            pred = defaultdict(list)
            succ = {b: rng.choices(labels[1:], k=rng.randrange(4)) for b in labels}
            for b, edges in succ.items():
                for dst in edges:
                    pred[dst].append(b)
            cfg = bce.CFG(SimpleNamespace(entry=0, succ=succ, pred=pred,
                                          blocks={b: [] for b in labels}))
            for b in cfg.dom:
                for target in set(succ[b]):
                    live, stack = set(), [0]
                    while stack:
                        x = stack.pop()
                        if x not in live:
                            live.add(x)
                            stack.extend(y for y in succ[x] if (x, y) != (b, target))
                    actual = {d for d in cfg.dom if target in cfg.dom[d]
                              and cfg.entry_edge.get(target) == b}
                    self.assertEqual(actual, set(cfg.dom) - live)


def train_sanity(paths):
    """Explicit, read-only integration run. Accept only the two training roots."""
    roots = [Path("/home/micah/work/pare-ood") / name
             for name in ("train25_harvest", "train50_extra_harvest")]
    for source in paths:
        path = Path(source).resolve()
        if path.suffix != ".ll" or not any(path.is_relative_to(r) for r in roots):
            raise ValueError("expected a training IR path")
        plan = bce.discover_bce(path)
        if any(site["proof"]["status"] != "proved_unsat" for site in plan["sites"]):
            raise AssertionError("unproved site")
        if any(d["reason"].startswith("invalid_") for d in plan["diagnostics"]):
            raise AssertionError("invalid training IR")
        print(path.name, json.dumps(plan["stats"]), flush=True)


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["--train"]:
        train_sanity(sys.argv[2:])
    else:
        unittest.main()

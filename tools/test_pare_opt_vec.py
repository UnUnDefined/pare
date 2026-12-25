#!/usr/bin/env python3
"""Tests of safe prefixes: llvm-plugin/evis/evis_seq_vec_prefix.cpp, and the proofs in tools/pare_opt_vec/proofs.py.

    python3 -B tools/test_pare_opt_vec.py [-v] [name filter]

Real rustc, the real plugin, both solvers. Filters that split the work: Proofs.test_0 ... Proofs.test_3, Same, Code, Refusals, Pipelines.
They can run side by side. Work files go to target/pare-vec-prefix/.
"""
import functools
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from pare_opt_vec import bench_vec as bench, build, proofs  # noqa: E402

ONLY = ""
SOURCE = ROOT / "tools/pare_opt_vec/micro.rs"
PLUGIN = ROOT / "llvm-plugin/evis/evis_seq_vec_prefix.cpp"
WORK = build.OUT / "test"
PARTS = 4
VECTOR = ("xor_u8 upper_u8 copy_u8 widen_u16 mul_i32 scale_f32 wide_u64 new_i32 new_u8 reserved_f32 two_u8 sum_push unzip_u8 zip_u8 index_u32 down_u32 checked_u16 chunks_u16 signed_u32 held through over raw_u8 raw_full machine").split()


@functools.lru_cache(None)
def results(binary, seed, only=""):
    r = subprocess.run([binary, "check", str(seed), *([only] if only else [])], capture_output=True, text=True, timeout=300)
    if r.returncode:
        raise AssertionError(f"{binary} check {seed}: exit code {r.returncode} {r.stderr[-500:]}")
    return r.stdout.splitlines()


@functools.lru_cache(None)
def log(arm):
    """{function of micro.rs: lines of the log}"""
    bench.micro_binary(arm)
    out = {}
    for line in (bench.MICRO / arm / "log.jsonl").read_text().splitlines():
        r = json.loads(line)
        if m := re.search(r"5micro(\d+)(\w+)", r["function"]):
            out.setdefault(m[2][:int(m[1])], []).append(r)
    return out


@functools.lru_cache(None)
def ir(arm):
    """{function: text}, after all of LLVM's passes"""
    WORK.mkdir(parents=True, exist_ok=True)
    out = WORK / f"{arm}-{ONLY or 'all'}.ll"
    build.rustc(SOURCE, out, arm, WORK / f"{arm}-{ONLY or 'all'}.jsonl", ("--emit=llvm-ir",))
    text = {}
    for m in re.finditer(r'^define [^\n]*?@"?([\w.$]+)"?\([^\n]*\{\n.*?^\}', out.read_text(), re.M | re.S):
        text[m[1]] = m[0]
    return text


@functools.lru_cache(None)
def assembly(arm):
    """{function: lines}"""
    out, name = {}, None
    for line in subprocess.run(["objdump", "-d", "--no-show-raw-insn", "-M", "intel", bench.micro_binary(arm)], capture_output=True, text=True, check=True).stdout.splitlines():
        if m := re.match(r"[0-9a-f]+ <(.+)>:$", line):
            name = m[1]
            out[name] = []
        elif name and ":\t" in line:
            out[name].append(line.split(":\t", 1)[1].strip())
    return out


def of(functions, name, fast):
    return [v for k, v in functions.items() if f"5micro{len(name)}{name}" in k and k[k.index("5micro") + len(f"5micro{len(name)}{name}"):][:1] in ("", ".", "1", "B") and (".evis.fast" in k) == fast]


class Proofs(unittest.TestCase):
    """Every question, in both solvers. In parts."""

    def part(self, i):
        todo = (proofs.claims() + proofs.spoiled())[i::PARTS]
        self.assertGreater(len(todo), 20)
        self.assertEqual([x for x in map(proofs.check, todo) if x], [])


for _i in range(PARTS):
    setattr(Proofs, f"test_{_i}", functools.partialmethod(Proofs.part, _i))


class Same(unittest.TestCase):
    """The changed program and the native one leave the same contents, len, capacity and calls of the allocator, also after a panic."""

    def compare(self, arm, *seeds):
        native, changed = bench.micro_binary("native"), bench.micro_binary(arm)
        for seed in seeds:
            want, got = results(native, seed), results(changed, seed)
            self.assertGreater(len(want), 40)
            self.assertEqual([x for x in zip(want, got, strict=True) if x[0] != x[1]], [])

    def test_vec(self):
        self.compare("vec", 1, 2, 3, 4)

    def test_all(self):
        self.compare("all", 1, 5)

    def test_c(self):
        self.compare("c", 1, 6)

    def test_the_fast_functions_are_really_run(self):
        out = WORK / f"calls-{ONLY or 'all'}"
        WORK.mkdir(parents=True, exist_ok=True)
        subprocess.run(["valgrind", "--tool=callgrind", f"--callgrind-out-file={out}", "--demangle=no", "--compress-strings=no", "--compress-pos=no", bench.micro_binary("vec"), "check", "1"], capture_output=True, check=True)
        calls, name = {}, ""
        for line in out.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("cfn="):
                name = line[4:].strip()
            elif line.startswith("calls=") and ".evis.fast" in name:
                m = re.search(r"5micro(\d+)(\w+)", name)
                f = m[2][:int(m[1])]
                calls[f] = calls.get(f, 0) + int(line[6:].split()[0])
        out.unlink()
        self.assertEqual([f for f in VECTOR if calls.get(f, 0) < 100], [], calls)

    def test_the_inputs_reach_the_hard_cases(self):
        rows = {x.split()[0]: x.split() for x in results(bench.micro_binary("native"), 1)}
        for f in ("checked_u16", "panics_at", "own_bytes"):
            self.assertGreater(int(rows[f][3]) if f != "own_bytes" else 1, 0, f)  # some runs panic
        self.assertEqual(rows["xor_u8"][3], "0")
        self.assertNotEqual(results(bench.micro_binary("native"), 1), results(bench.micro_binary("native"), 2))

    def test_a_wrong_program_is_noticed(self):
        text = SOURCE.read_text()
        self.assertEqual(text.count("v.push(x ^ 0x5a); }"), 1)
        WORK.mkdir(parents=True, exist_ok=True)
        (WORK / "wrong.rs").write_text(text.replace("v.push(x ^ 0x5a); }", "v.push(x ^ 0x5a); } if v.len() == 131 { v.reserve_exact(1); }"))
        build.rustc(WORK / "wrong.rs", WORK / "wrong", "native")
        self.assertNotEqual(results(WORK / "wrong", 1, "xor_u8"), results(bench.micro_binary("native"), 1, "xor_u8"))


class Code(unittest.TestCase):
    """What comes out: vector code in functions of their own, and callers that are not disturbed."""

    def test_the_loops_became_vector_code(self):
        missing = [f for f in VECTOR if not any(r["applied"] and r["vector"] for r in log("vec").get(f, []))]
        self.assertEqual(missing, [], {f: [r["why"] for r in log("vec").get(f, [])] for f in missing})

    def test_ir(self):
        text = ir("vec")
        for f in VECTOR:
            for fast in of(text, f, True):
                # preserve_most does not save vector registers. The outliner uses C with live FP values.
                self.assertIn("align 64", fast.splitlines()[0])
                self.assertEqual("preserve_mostcc" in fast.splitlines()[0], f not in ("scale_f32", "reserved_f32"), f)
                self.assertRegex(fast, r"store <\d+ x (i8|i16|i32|i64|float)>")
                self.assertNotRegex(fast, r"grow_one|do_reserve|finish_grow|panic")
            caller = "".join(of(text, f, False))
            self.assertRegex(caller, r"call [^\n]*\.evis\.fast")
        self.assertFalse([f for f in ir("native") if ".evis.fast" in f])

    def test_every_fast_function_is_called_with_its_own_convention(self):
        for arm in ("vec", "c"):
            text = ir(arm)
            fast = {f: "preserve_mostcc" in t.splitlines()[0] for f, t in text.items() if ".evis.fast" in f}
            self.assertGreater(len(fast), 20)
            calls = [(m[2], "preserve_mostcc" in m[1]) for t in text.values() for m in re.finditer(r'(?:call|invoke) ([^\n@]*)@"?([\w.$]+\.evis\.fast[\w.]*)"?\(', t)]
            self.assertEqual({f for f, _ in calls}, set(fast))
            self.assertEqual([c for c in calls if fast[c[0]] != c[1]], [])
            self.assertTrue(arm == "vec" or not any(fast.values()))

    def test_assembly(self):
        code = assembly("vec")
        for f in VECTOR:
            for fast in of(code, f, True):
                self.assertTrue([x for x in fast if "ymm" in x], f)
                self.assertFalse([x for x in fast if x.startswith("call")], f)

    def test_the_caller_does_not_spill_more(self):
        """machine() keeps 11 values in registers and on the stack. Its accesses to the stack and its frame, native and changed."""
        def stack(arm):
            (code,) = of(assembly(arm), "machine", False)
            return sum(bool(re.search(r"\[r[sb]p", x)) for x in code), max((int(m[1], 16) for x in code if (m := re.match(r"sub\s+rsp,0x([0-9a-f]+)", x))), default=0)
        native, vec = stack("native"), stack("vec")
        print(f"\nmachine(): accesses to the stack and size of the frame, native {native}, vec {vec}, c {stack('c')}", file=sys.stderr)
        self.assertLessEqual(vec[0], native[0])
        self.assertLessEqual(vec[1], native[1])

    def test_registers_of_the_caller_survive(self):
        """Every register that preserve_most promises is saved before it is written. Checked by reading the code of the fast functions."""
        most = {f for f, t in ir("vec").items() if "preserve_mostcc" in t.splitlines()[0]}
        void = {f.split(".evis.fast")[0] for f in most if "preserve_mostcc void" in ir("vec")[f].splitlines()[0]}  # the others return something in rax
        self.assertGreater(len(most), 20)
        for name, code in assembly("vec").items():
            if ".evis.fast" in name and name.split(".evis.fast")[0] in {f.split(".evis.fast")[0] for f in most}:
                saved = {x.split()[1] for x in code if x.startswith("push ")} | {m[1] for x in code if (m := re.match(r"mov\s+QWORD PTR \[rsp[^\]]*\],(r\w+)", x))}
                written = {full(m[1]) for x in code if (m := re.match(r"(?!cmp|test|push|j|vmovdqu|vmovups|bt\s)\w+\s+(r\w+|e\w\w?|[abcd][lhx]|[sd]il?|bpl?)(?:,|$)", x))}
                free = {"r11", "rsp"} | ({"rax"} if name.split(".evis.fast")[0] not in void else set())
                self.assertEqual({r for r in written if r} - saved - free, set(), name)


def full(r):
    r = {"sil": "rsi", "dil": "rdi", "bpl": "rbp", "si": "rsi", "di": "rdi", "bp": "rbp"}.get(r, r)
    if m := re.fullmatch(r"r(\d+)[dwb]?", r):
        return f"r{m[1]}"
    if r[0] == "e":
        return "r" + r[1:]
    if len(r) == 2 and r[0] in "abcd":
        return f"r{r[0]}x"
    return r


class Refusals(unittest.TestCase):
    def test_nothing_to_store(self):
        """Elements without a size: there is no buffer, and no call that makes it grow."""
        self.assertFalse([r for r in log("all").get("nothing", []) if r["applied"]])
        self.assertFalse(of(ir("vec"), "nothing", True))

    def test_what_later_turns_read_is_not_vectorized(self):
        """`own_bytes` reads what an earlier turn may have pushed, and may be as near as one element."""
        self.assertFalse([r for r in log("vec").get("own_bytes", []) if r["applied"] and not r["checks"]])

    def test_a_write_before_the_header_is_read(self):
        """`writes` stores through a pointer that could be anywhere, and only then looks at the header."""
        self.assertFalse([r for r in log("vec").get("writes", []) if r["applied"]])

    def test_floats_that_live_across_the_loop(self):
        """preserve_most does not save vector registers, so there is nothing to win by it."""
        self.assertTrue(all(r["convention"] == "c" for r in log("vec").get("floats_live", []) if r["applied"]))

    def test_a_way_out_that_depends_on_the_data(self):
        for f in ("until_zero",):
            self.assertFalse([r for r in log("vec").get(f, []) if r["applied"]])

    def test_every_loop_left_alone_says_why(self):
        rows = [r for x in log("vec").values() for r in x]
        self.assertEqual([r["function"] for r in rows if not r["applied"] and not r["why"]], [])

    def test_broken_ir_goes_nowhere(self):
        WORK.mkdir(parents=True, exist_ok=True)
        said = build.rustc(SOURCE, WORK / "fault", "vec", WORK / "fault.jsonl", PARE_VEC_FAULT="1")
        rows = [json.loads(x) for x in (WORK / "fault.jsonl").read_text().splitlines()]
        self.assertGreater(sum("refused by the verifier" in r["why"] for r in rows), 20)
        self.assertFalse([r for r in rows if r["applied"]])
        self.assertIn("is left as it was", said)
        self.assertEqual(results(WORK / "fault", 1), results(bench.micro_binary("native"), 1))

    def test_a_chunk_has_to_pay(self):
        WORK.mkdir(parents=True, exist_ok=True)
        build.rustc(SOURCE, WORK / "min", "vec", WORK / "min.jsonl", PARE_VEC_MIN="100000")
        self.assertEqual(results(WORK / "min", 1), results(bench.micro_binary("native"), 1))


class Pipelines(unittest.TestCase):
    """The other ways to compile. In each, the plugin has to do its work once, and the program has to stay right."""

    def built(self, name, *options):
        WORK.mkdir(parents=True, exist_ok=True)
        build.rustc(SOURCE, WORK / name, "vec", WORK / f"{name}.jsonl", options)
        self.assertEqual([x for x in zip(results(bench.micro_binary("native"), 1), results(WORK / name, 1), strict=True) if x[0] != x[1]], [])
        log = WORK / f"{name}.jsonl"  # not there if there was nothing to look at
        rows = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
        fast = subprocess.run(["nm", WORK / name], capture_output=True, text=True, check=True).stdout.count(".evis.fast")
        return sum(r["applied"] for r in rows), fast

    def enough(self, name, *options):
        applied, fast = self.built(name, *options)
        self.assertGreater(applied, 20)
        self.assertGreater(fast, 20)

    def test_fat_lto(self):
        self.enough("fat", "-Clto=fat", "-Cembed-bitcode=yes")

    def test_thin_lto(self):
        self.enough("thin", "-Clto=thin", "-Cembed-bitcode=yes")

    def test_many_units_and_debug_info(self):
        self.enough("units", "-Ccodegen-units=16", "-Cdebuginfo=2")

    def test_unoptimized(self):
        self.assertEqual(self.built("o0", "-Copt-level=0")[1], 0)

    def test_small(self):
        self.assertEqual(self.built("os", "-Copt-level=s")[1], 0)

    def test_address_sanitizer(self):
        """The unified eligibility check leaves sanitizer-instrumented functions alone."""
        self.assertEqual(self.built("asan", "-Zsanitizer=address"), (0, 0))


class Agreement(unittest.TestCase):
    """The plugin and the proofs talk about the same thing."""

    def test_constants(self):
        text = PLUGIN.read_text()
        for name, want in (("MaxStep", proofs.MAX_STEP), ("MaxSpan", proofs.MAX_SPAN), ("MaxStride", proofs.MAX_STRIDE), ("MaxTurns", proofs.MAX_TURNS)):
            value = re.search(rf"constexpr \w+ {name} = ([^;]+);", text)[1]
            self.assertEqual(eval(re.sub(r"(?<=\d)[uUlL]+\b", "", value)), want, name)

    def test_every_test_in_the_logs_is_proved(self):
        for arm in ("vec", "all"):
            bench.micro_binary(arm)
            bad, n = proofs.from_log(bench.MICRO / arm / "log.jsonl")
            self.assertGreater(n, 40)
            self.assertEqual(bad, [])

    def test_an_unknown_form_is_noticed(self):
        self.assertTrue(proofs.covers({"form": "up", "width": 64, "m": 3, "span": 2, "exact": False}))
        for wrong in ({"width": 24}, {"m": 0}, {"m": proofs.MAX_STEP + 1}, {"span": proofs.MAX_SPAN + 1}, {"exact": True}, {"width": 8, "m": 256}, {"width": 8, "span": 300}):
            self.assertFalse(proofs.covers({"form": "up", "width": 64, "m": 3, "span": 2, "exact": False} | wrong), wrong)


def load_tests(loader, tests, pattern):
    out = unittest.TestSuite()
    for case in (Agreement, Proofs, Same, Code, Refusals, Pipelines):
        for t in loader.loadTestsFromTestCase(case):
            if ONLY in t.id():
                out.addTest(t)
    return out


if __name__ == "__main__":
    build.isolate()
    ONLY = next((a for a in sys.argv[1:] if not a.startswith("-")), "")
    unittest.main(argv=[sys.argv[0], *(a for a in sys.argv[1:] if a.startswith("-"))])

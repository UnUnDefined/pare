#!/usr/bin/env python3
"""Tests of `pare_x86_core`, and of the two kernels that are written down in Python as well: the match copy and the limbs.

    Features, Strings, Elf, Solver   the helpers, and that they fail closed
    Semantics                        what the executor refuses
    Hardware                         every modelled instruction against this processor
    EveryLength                      the inductive proofs of the shipped kernels
    Traps                            broken kernels, most of them right at every listed length
    Tables, Copies                   the match copy: its tables, its proofs, and many ways to break it
    Antt                             what counts as accepted by AnTT
    Structure                        one copy of each part, and nothing above the core is imported

A trap shows two things: the finite list of lengths that used to be the whole proof
accepts the broken kernel, and the proof for every length does not.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import random
import re
import signal
import subprocess
import sys
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import iced_x86 as iced  # noqa: E402
import z3 as z  # noqa: E402

from pare_opt_x86 import limbs as shipped_limbs  # noqa: E402
from pare_x86_core import antt_runner, cache, elf, features, inductive as I, llvm_cstr, lz77_copy, lz77_proof, model_check, solver as S  # noqa: E402
from pare_x86_core import x86sem as X  # noqa: E402
from pare_x86_core.solver import Reject, bv  # noqa: E402

AVX2, SSE = lz77_copy.synth_lz77_copy_avx2(), lz77_copy.synth_lz77_copy_sse()


class Kernel:
    """Bytes and labels, from a shipped kernel or from an edited copy of its text."""

    def __init__(self, base, asm=None):
        self.symbol = base.symbol
        self.asm = base.asm_source if asm is None else asm
        self.code_bytes, self.labels = elf.assemble(base.symbol, self.asm)
        self.code_sha256 = S.digest(self.code_bytes)
        if asm is None:
            assert self.code_bytes == base.code_bytes


def edited(base, old: str, new: str, count: int = 1) -> Kernel:
    """`base` with the pattern `old` replaced; it must occur exactly `count` times."""
    asm, n = re.subn(old, new, base.asm_source, flags=re.M)
    assert n == count, (old, n)
    return Kernel(base, asm)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class Features(unittest.TestCase):
    def test_a_feature_brings_what_it_implies(self):
        on = features.enabled
        self.assertLessEqual({"avx", "sse4.2", "sse4.1", "ssse3", "sse3", "sse2", "sse"}, on("+avx2"))
        self.assertLessEqual({"avx", "pclmulqdq"}, on("+vpclmulqdq"))
        self.assertEqual(on(""), set())
        self.assertEqual(on("+pclmul"), on("+pclmulqdq"))

    def test_a_minus_takes_its_dependants_whatever_the_order(self):
        on = features.enabled
        for raw in ("+avx2,+vpclmulqdq,-avx", "-avx,+avx2,+vpclmulqdq"):
            self.assertFalse(on(raw) & {"avx", "avx2", "vpclmulqdq"}, raw)
        self.assertFalse(on("+pclmulqdq,+sse4.1,+gfni,-sse2") & {"sse2", "pclmulqdq", "sse4.1", "gfni"})
        self.assertNotIn("vpclmulqdq", on("+vpclmulqdq,-pclmul"))
        self.assertIn("avx", on("+avx2,+vpclmulqdq,-avx2"))              # vpclmulqdq still needs it
        self.assertNotIn("sse2", on("+soft-float", ("sse2",)))
        self.assertNotIn("sse2", on("-sse2", ("sse2",)))                  # over a baseline too

    def test_required_features(self):
        self.assertTrue(features.check_required_features(("bmi1", "pclmul"), ("bmi", "pclmulqdq")))
        self.assertFalse(features.check_required_features(("adx",), ("bmi2",)))
        self.assertTrue(features.check_required_features(("adx",), None))
        self.assertFalse(features.check_required_features(("adx",), ()))


class Strings(unittest.TestCase):
    def test_every_byte_survives_the_way_llvm_prints_it(self):
        data = bytes(range(256))
        text = "".join("\\\\" if b == 0x5C else chr(b) if 32 <= b < 127 and b != 0x22 else f"\\{b:02X}" for b in data)
        self.assertEqual(llvm_cstr.decode(text), data)
        self.assertEqual(llvm_cstr.constant(text, 256), data)

    def test_a_backslash_does_not_start_an_escape_of_its_neighbour(self):
        self.assertEqual(llvm_cstr.decode(r"\\41"), b"\\41")
        self.assertEqual(llvm_cstr.decode(r"\5C\\\5c"), b"\\\\\\")

    def test_malformed_literals_are_errors(self):
        for text in ("\\", "\\4", "\\G0", "\\n", "ab\\", 'a"b', "a\nb", "\u00e9", "\\0g"):
            with self.assertRaises(ValueError):
                llvm_cstr.decode(text)
            self.assertIsNone(llvm_cstr.constant(text, 1))
        self.assertIsNone(llvm_cstr.constant("abc", 4))


class Elf(unittest.TestCase):
    CALLER = """
    #include <string.h>
    unsigned long KERNEL(unsigned long *, const unsigned long *, unsigned long, unsigned long, unsigned long);
    int main(void) { unsigned long a[2] = {~0ul, 1}, b[2] = {1, 2};
                     return KERNEL(a, b, 1, 2, 0) != 0 || a[0] != 0 || a[1] != 4; }
    """

    def test_embed_link_and_audit(self):
        k = Kernel(shipped_limbs.synth_adx_mul_acc())
        with tempfile.TemporaryDirectory() as td:
            obj, binary = elf.embed({k.symbol: k}, Path(td) / "k.o"), Path(td) / "main"
            described = subprocess.check_output(["readelf", "-WsSg", str(obj)], text=True)
            self.assertRegex(described, rf"WEAK\s+HIDDEN\s+\d+ {k.symbol}\b")
            self.assertRegex(described, rf"\.text\.{k.symbol}\s+PROGBITS.*AXG\s+\d+\s+\d+\s+32\b")
            self.assertIn("COMDAT group section", described)
            (Path(td) / "main.c").write_text(self.CALLER.replace("KERNEL", k.symbol))
            subprocess.run(["cc", "-O1", "-o", str(binary), str(Path(td) / "main.c"), str(obj)], check=True)
            self.assertEqual(subprocess.run([str(binary)]).returncode, 0)

            def audit(path):
                return list(elf.audit(path, "pare_adx_", "test", lambda sym, code: (k, lambda: "proof")))
            self.assertEqual(audit(binary), [dict(symbol=k.symbol, cert_key=k.symbol, bytes_len=len(k.code_bytes),
                                                  bytes_sha256=k.code_sha256, proof="proof")])
            data = bytearray(binary.read_bytes())
            data[bytes(data).index(k.code_bytes) + 9] ^= 1
            patched = Path(td) / "patched"
            patched.write_bytes(bytes(data))
            with self.assertRaisesRegex(ValueError, "unexpected linked test kernel bytes"):
                audit(patched)

    def test_wrong_name_wrong_hash_and_relocations_are_refused(self):
        k = Kernel(shipped_limbs.synth_adx_mul_acc())
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError, "symbol mismatch"):
                elf.embed({"other": k}, Path(td) / "a.o")
            k.code_sha256 = "0" * 64
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                elf.embed({k.symbol: k}, Path(td) / "a.o")
        with self.assertRaisesRegex(ValueError, "position independent"):
            elf.assemble("f", "    call somewhere_else\n    ret")

    def test_cache_key_covers_every_core_file_and_an_entry_is_whole(self):
        with tempfile.TemporaryDirectory() as td:
            package = Path(td) / "proof.py"
            package.write_text("a")
            first = cache.verifier_digest(package, ("proof.py",), "z3 4")
            package.write_text("b")
            self.assertEqual(len({first, cache.verifier_digest(package, ("proof.py",), "z3 4"),
                                  cache.verifier_digest(package, ("proof.py",), "z3 5")}), 3)
            real, cache.CORE = cache.CORE, Path(td)
            try:                                                        # the core's files count as well
                (Path(td) / "x86sem.py").write_text("one")
                before = cache.verifier_digest(package, ("proof.py",))
                (Path(td) / "x86sem.py").write_text("two")
                self.assertNotEqual(before, cache.verifier_digest(package, ("proof.py",)))
            finally:
                cache.CORE = real
            entry = Path(td) / "entry.json"
            with cache.locked(entry):
                cache.publish(entry, b"{}")
            self.assertEqual(entry.read_bytes(), b"{}")


class Solver(unittest.TestCase):
    x, y = z.BitVecs("x y", 64)

    def test_only_two_unsat_answers_prove(self):
        x = self.x
        out = S.decide([("sat", x == 3), ("unsat", z.And(x == 3, x == 4))], stop_early=False)
        self.assertEqual((out["proved"], out["failed"]), (False, {"sat": ("sat", "sat")}))
        self.assertTrue(S.decide([("unsat", z.And(x == 3, x == 4))])["proved"])
        for queries in ([], [("same", x == 3), ("same", x == 4)], [("bad", "(set-logic QF_BV)(assert (bvfoo))")]):
            with self.assertRaises(Reject):
                S.decide(queries)
        with self.assertRaises(Reject):
            S.prove(x == 3, "false claim")

    def test_a_timeout_is_not_a_proof(self):
        p, q = z.BitVecs("p q", 64)
        factor = z.And(z.ZeroExt(64, p) * z.ZeroExt(64, q) == bv(0xFFFFFFFFFFFFFFC5 * 0xFFFFFFFFFFFFFFAD, 128),
                       z.UGT(p, 1), z.UGT(q, 1), z.ULT(p, q))
        out = S.decide([("hard", factor)], budget_ms=200)
        self.assertFalse(out["proved"])

    def test_a_crashed_child_is_run_once_more_and_no_more(self):
        done = lambda code, out=b"": subprocess.CompletedProcess([], code, out, b"")
        runs = [done(-signal.SIGSEGV), done(0, b"ok")]
        self.assertEqual(S.checked(lambda: runs.pop(0), "child"), (b"ok", True))
        runs = [done(-signal.SIGSEGV), done(-signal.SIGABRT), done(0, b"late")]
        with self.assertRaises(Reject):
            S.checked(lambda: runs.pop(0), "child")
        self.assertEqual(len(runs), 1)
        runs = [done(1), done(0, b"late")]                                # an ordinary failure is final
        with self.assertRaises(Reject):
            S.checked(lambda: runs.pop(0), "child")
        with self.assertRaisesRegex(Reject, "exited -"):                  # a real signal, both times
            S.in_child("import os, signal; os.kill(os.getpid(), signal.SIGSEGV)", b"", "child")

    def test_children_are_bounded(self):
        out, _ = S.in_child("print([resource.getrlimit(r)[0] for r in (resource.RLIMIT_CORE, resource.RLIMIT_AS)],"
                            " resource.getrlimit(resource.RLIMIT_STACK)[0] != resource.RLIM_INFINITY)", b"", "child")
        self.assertEqual(out.decode().strip(), f"[0, {S.MEMORY_LIMIT}] True")
        with self.assertRaisesRegex(Reject, "MemoryError"):
            S.in_child(f"bytearray({S.MEMORY_LIMIT} + 1)", b"", "child")

    def _terms(self, count: int, seed: int):
        """Random terms over x, y and a Boolean, using the operators the executor uses."""
        rng = random.Random(seed)
        pool = [self.x, self.y, bv(0x8000000000000001), bv(63)]
        flags = [z.Bool("p"), self.x == self.y]
        for _ in range(count):
            a, b, c = rng.choice(pool), rng.choice(pool), rng.choice(flags)
            pool.append(rng.choice([
                lambda: a + b, lambda: a - b, lambda: a * b, lambda: a & b, lambda: a | b, lambda: a ^ b,
                lambda: ~a, lambda: -a, lambda: a << (b & 63), lambda: z.LShR(a, b), lambda: a >> b,
                lambda: z.If(c, a, b), lambda: z.Concat(z.Extract(7, 0, a), z.Extract(63, 8, b)),
                lambda: z.SignExt(32, z.Extract(40, 9, a)), lambda: z.ZeroExt(60, z.Extract(3, 0, a))])())
            flags.append(rng.choice([lambda: z.ULT(a, b), lambda: a < b, lambda: z.ULE(a, b), lambda: a >= b,
                                     lambda: z.And(c, a != b), lambda: z.Not(c), lambda: z.Xor(c, a == b)])())
        return pool[4:], flags[2:]

    def test_the_integer_evaluator_agrees_with_z3(self):
        words, flags = self._terms(120, 1)
        rng, run = random.Random(2), S.Evaluator(words + flags)
        for _ in range(20):
            values = dict(x=rng.getrandbits(64), y=rng.choice((0, 1, 63, 1 << 63, rng.getrandbits(64))), p=rng.getrandbits(1))
            fixed = [(self.x, bv(values["x"])), (self.y, bv(values["y"])), (z.Bool("p"), z.BoolVal(bool(values["p"])))]
            want = [z.simplify(z.substitute(t, *fixed)) for t in words + flags]
            self.assertEqual(run.run(values), [w.as_long() if z.is_bv(w) else int(z.is_true(w)) for w in want])

    def test_the_printed_query_is_the_term(self):
        _, flags = self._terms(80, 3)
        printer = S.Printer()
        for flag in flags[::4]:
            parsed = z.parse_smt2_string(printer.query(flag))
            both = z.Solver()
            both.add(z.Xor(z.And(*parsed), flag))
            self.assertEqual(both.check(), z.unsat)


# ---------------------------------------------------------------------------
# The executor
# ---------------------------------------------------------------------------


def run_code(asm: str, regions=(), args=None):
    """The final states of straight code, from fully symbolic registers and flags."""
    code, _ = elf.assemble("f", asm + "\n    ret")
    run = I.Bounded(I.Program(code), "f", args or {}, regions)
    return run, list(run.paths())


class Semantics(unittest.TestCase):
    BUF = z.BitVec("buf", 64)

    def buffer(self, size: int, **options):
        return I.Region("buf", self.BUF, size, writable=True, **options)

    def test_registers_and_flags_start_unknown(self):
        run, (st,) = run_code("    mov rax, rcx\n    adc rax, 0\n    vmovdqa ymm1, ymm15\n    vzeroupper")
        self.assertTrue({"init_rcx", "init_CF"} <= S.Symbols()(st.gpr[X.RAX]))
        self.assertIn("init_ymm15", S.Symbols()(st.vec[1]))
        with self.assertRaisesRegex(Reject, "depends on data"):
            run_code("    mov rax, [rcx]", [self.buffer(8)], {X.RDI: self.BUF})

    def test_lea_is_base_plus_scaled_index_plus_displacement(self):
        _, (st,) = run_code("    lea rax, [rdi + 8*rsi - 77]\n    lea edx, [rsi + 4*rdi + 5]")
        d, s = st.env.ctx.entry[X.RDI], st.env.ctx.entry[X.RSI]
        S.prove_all([("lea64", st.gpr[X.RAX] != d + (s << 3) - 77),
                     ("lea32", st.gpr[X.RDX] != z.ZeroExt(32, z.Extract(31, 0, s + (d << 2) + 5)))])

    def test_an_address_of_32_bits_is_not_ip_relative(self):
        """[eip + disp32] is the usual encoding with a 67 in front. The sum is cut to 32 bits, so it can be another address."""
        table = "    jmp .Lend\n.Ltable:\n    .quad 0x1122334455667788\n.Lend:\n"
        _, (st,) = run_code("    mov rax, [rip + .Ltable]\n" + table)
        self.assertEqual(st.gpr[X.RAX].as_long(), 0x1122334455667788)
        for op in ("mov rax, [{} + .Ltable]", "lea rax, [{} + .Ltable]", "movzx eax, byte ptr [{} + .Ltable]"):
            good, _ = elf.assemble("f", "    " + op.format("rip") + "\n" + table)
            bad, _ = elf.assemble("f", "    " + op.format("eip") + "\n" + table)
            self.assertEqual(bad[0], 0x67)
            self.assertEqual(bad[1:4], good[:3])
            self.assertTrue(iced.Decoder(64, bad, ip=0).decode().is_ip_rel_memory_operand)  # this is what misled the executor
            run_code("    " + op.format("rip") + "\n" + table)
            with self.assertRaisesRegex(Reject, "32 bits"):
                run_code("    " + op.format("eip") + "\n" + table)

    def test_access_widths_and_bounds_are_exact(self):
        for op, size in (("mov eax, [rdi]", 4), ("movzx eax, byte ptr [rdi]", 1), ("vmovdqu ymm0, [rdi]", 32),
                         ("movdqu xmm0, [rdi]", 16), ("vpmovzxbw ymm0, [rdi]", 16), ("vpbroadcastd ymm0, [rdi]", 4),
                         ("mov [rdi], ax", 2), ("vpextrq [rdi], xmm0, 1", 8)):
            text = f"    {op}\n    vzeroupper"
            run_code(text, [self.buffer(size)], {X.RDI: self.BUF})
            with self.assertRaisesRegex(Reject, "OUT-OF-BOUNDS"):
                run_code(text, [self.buffer(size - 1)], {X.RDI: self.BUF})
            with self.assertRaisesRegex(Reject, "OUT-OF-BOUNDS"):
                run_code(text.replace("[rdi]", "[rdi - 1]"), [self.buffer(size)], {X.RDI: self.BUF})

    def test_aligned_moves_need_a_known_alignment(self):
        for op, n in (("vmovdqa ymm0, [rdi]", 32), ("movdqa xmm0, [rdi]", 16), ("vmovdqa [rdi], ymm0", 32),
                      ("pshufb xmm0, [rdi]", 16)):
            text = f"    {op}\n    vzeroupper"
            run_code(text, [self.buffer(64, align=n)], {X.RDI: self.BUF})
            for bad in (self.buffer(64), self.buffer(64, align=n // 2)):
                with self.assertRaisesRegex(Reject, "unaligned address"):
                    run_code(text, [bad], {X.RDI: self.BUF})
        run_code("    vpshufb ymm0, ymm0, [rdi]\n    vzeroupper", [self.buffer(32)], {X.RDI: self.BUF})

    def test_what_a_kernel_may_not_do(self):
        with self.assertRaisesRegex(Reject, "vzeroupper"):
            run_code("    vpxor ymm0, ymm0, ymm0")
        with self.assertRaisesRegex(Reject, "unmodelled instruction"):
            run_code("    cpuid")
        with self.assertRaisesRegex(Reject, "unmodelled instruction"):
            run_code("    call .Lnext\n.Lnext:")
        with self.assertRaisesRegex(Reject, "read-only"):
            run_code("    mov [rdi], rax", [I.Region("buf", self.BUF, 8)], {X.RDI: self.BUF})
        run, _ = run_code("    mov rbx, rdi")
        self.assertFalse(S.decide(run.queries())["proved"])               # rbx is the caller's

    def test_a_model_that_forgets_an_operand_is_refused(self):
        """iced-x86 says what each instruction reads and writes; the model must do exactly that."""
        for name, lazy in (("ADD", lambda st, ins: [(None, ins.next_ip)]),
                           ("MOVZX", lambda st, ins: st.set_reg(ins.op0_register, bv(0, 32)) or [(None, ins.next_ip)])):
            code = getattr(iced.Mnemonic, name)
            real, X._EXEC[code] = X._EXEC[code], lazy
            try:
                with self.assertRaisesRegex(Reject, "footprint"):
                    run_code("    add rax, rdi\n    movzx eax, byte ptr [rdi]", [self.buffer(1)], {X.RDI: self.BUF})
            finally:
                X._EXEC[code] = real


# ---------------------------------------------------------------------------
# The processor
# ---------------------------------------------------------------------------


def shipped():
    """The kernels that the core or its callers write down. Those that are only in the plugin are compared by `pare_opt_x86/proofs.py`."""
    return [AVX2, SSE, shipped_limbs.synth_adx_mul_acc()]


class Hardware(unittest.TestCase):
    NAMED = ("adcx adox mulx sbb dec neg pclmulqdq vpclmulqdq vpmaddwd vgf2p8affineqb vpshufb vpmovmskb tzcnt bsf "
             "popcnt vzeroupper lea vmovdqa movdqa").upper().split()

    def clean(self, out, instructions: int):
        self.assertEqual(out["mismatches"], [])
        self.assertGreaterEqual(out["instructions"], instructions)

    def test_every_modelled_form(self):
        out = model_check.check_forms(trials=60)
        self.assertEqual(out["untested"], [])
        self.clean(out, 900)
        code, _ = elf.assemble("forms", "\n".join(model_check.forms()))
        covered = {X.MNEMONIC[i.mnemonic] for i in iced.Decoder(64, code, ip=0)}
        self.assertLessEqual(set(self.NAMED), covered)

    def test_every_instruction_of_the_shipped_kernels(self):
        encodings = {}
        for k in shipped():
            encodings.update(dict.fromkeys(model_check.encodings_of(k.code_bytes, sorted(I.Program(k.code_bytes).reachable))))
        self.clean(model_check.check_parallel(list(encodings), trials=60), 150)

    def test_jrcxz(self):
        """The one conditional jump that `setcc` cannot stand in for."""
        code, _ = elf.assemble("probe", "    mov rcx, rdi\n    xor eax, eax\n    jrcxz .Lzero\n    ret\n"
                                        ".Lzero:\n    mov eax, 1\n    ret")
        values = [0, 1, 0xFF, 1 << 31, 1 << 32, 0xFFFFFFFF00000000, (1 << 64) - 1]
        run = model_check.run_isolated(
            "import json, ctypes\nfrom pare_x86_core.model_check import Executable\n"
            "e = Executable(sys.stdin.buffer.read(), ctypes.c_uint64, (ctypes.c_uint64,))\n"
            "print(json.dumps([e.call(v) for v in json.loads(sys.argv[1])]))", code, args=(json.dumps(values),))
        self.assertEqual(run.returncode, 0, run.stderr)
        paths = list(I.Bounded(I.Program(code), "probe", {}, ()).paths())
        self.assertEqual(len(paths), 2)
        rdi = paths[0].env.ctx.entry[X.RDI]
        model = [next(st.gpr[X.RAX].as_long() for st in paths if z.is_true(z.simplify(z.substitute(
            S.conj(*st.pc), (rdi, bv(v)))))) for v in values]
        self.assertEqual(json.loads(run.stdout), model)

    def test_a_wrong_model_is_seen(self):
        """The check itself: three wrong formulas, in a child so that nothing else sees them."""
        run = model_check.run_isolated("""
import json
import z3 as z
from pare_x86_core import elf, model_check as M, x86sem as X
def patch(name, change):
    code = getattr(X._M, name); real = X._EXEC[code]
    def wrong(st, ins):
        out = real(st, ins); change(st, ins); return out
    X._EXEC[code] = wrong
def no_carry(st, ins): st.flags["OF"] = z.BoolVal(False)
def swapped(st, ins): st.vec[3] = z.Concat(z.Extract(127, 0, st.vec[3]), z.Extract(255, 128, st.vec[3]))
def low_only(st, ins): st.gpr[X.RBX] = st.gpr[X.RBX] & X.bv(0xFFFFFFFF)
patch("ADOX", no_carry); patch("VPSHUFB", swapped); patch("MULX", low_only)
code, _ = elf.assemble("f", "adox rbx, r9\\nvpshufb ymm3, ymm1, ymm2\\nmulx rbx, r9, rax\\nadcx rbx, r9")
print(json.dumps(M.check_instructions(M.encodings_of(code), trials=60)["mismatches"]))
""")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual([text.split()[0] for text, _ in json.loads(run.stdout)], ["adox", "vpshufb", "mulx"])


# ---------------------------------------------------------------------------
# Proofs for every length
# ---------------------------------------------------------------------------


def limbs(k: Kernel, length=None, same_base: bool = False):
    return I.LimbProof(I.Program(k.code_bytes), k.labels, shipped_limbs.SHAPE, same_base=same_base, length=length).run()


def outcome(queries, **options):
    """(proved, why not): the answers to the failed queries, or the text of a refusal."""
    try:
        out = S.decide(queries(), **options)
    except Reject as why:
        return False, str(why)
    return out["proved"], out["failed"]


class EveryLength(unittest.TestCase):
    def proved(self, queries, at_least: int):
        out = S.decide(queries, stop_early=False)
        self.assertTrue(out["proved"], (out["failed"], out["missing"]))
        self.assertGreaterEqual(out["queries"], at_least)

    def test_adx_multiply_accumulate(self):
        for same_base in (False, True):
            with self.subTest(same_base=same_base):
                self.proved(limbs(Kernel(shipped_limbs.synth_adx_mul_acc()), same_base=same_base), 10)

    def test_lz77_every_distance_and_length(self):
        """The SSE kernel in full: dist >= 16 as a symbol, 0..15 one by one, len always a symbol.

        `pare_opt_x86_ext/proofs.py` does the same for the AVX2 kernel, which is the one in the plugin.
        """
        r = lz77_proof.verify_lz77_kernel(SSE, bounded=False)
        self.assertTrue(r.verified, r.details)
        self.assertEqual(r.details["method"], "inductive")


# ---------------------------------------------------------------------------
# Kernels that must be refused
# ---------------------------------------------------------------------------

HALF = {"rcx": "ecx", "rdx": "edx", "r8": "r8d", "r9": "r9d"}


def counter_32(base) -> Kernel:
    """The group counter of a limb kernel loses its upper half: wrong from 2^35 limbs on."""
    m = re.search(r"dec (\w+)(?=\s+jn[ez] \.Lloop\b)", base.asm_source)
    return edited(base, rf"dec {m[1]}(?=\s+jn[ez] \.Lloop\b)", f"dec {HALF[m[1]]}")


def drops_long_tails(base, limit: int = 24) -> Kernel:
    """No tail once there are more than two groups: right up to 24 limbs, and at every multiple of 8."""
    m = re.search(r"mov (\w+), (\w+)\n    and (\w+), 7\n", base.asm_source)
    return edited(base, r"(mov \w+, \w+\n    and \w+, 7\n)",
                  rf"\1    cmp {m[2]}, {limit}\n    jb .Lkeep\n    xor {m[3]}, {m[3]}\n.Lkeep:\n")


class Traps(unittest.TestCase):
    SHORT = (0, 1, 7, 8, 9, 16, 17)                 # what the finite proof of a limb kernel looked at

    def refused(self, queries, says=None, **options):
        """Both solvers found a counterexample, or the refusal says exactly `says`."""
        ok, why = outcome(queries, **options)
        self.assertFalse(ok)
        if says is None:
            self.assertIn(("sat", "sat"), why.values() if isinstance(why, dict) else why)
        else:
            self.assertIn(says, why)

    def missed_by_the_list_and_refused(self, make, lengths, wrong_at=None, says=None, there=None):
        """`make(n)` states the property at length n, `make(None)` for all lengths."""
        ok, why = outcome(lambda: [q for n in lengths for q in make(n)], stop_early=False)
        self.assertTrue(ok, ("the finite list should accept this kernel", why))
        self.refused(lambda: make(None), says, budget_ms=20000)
        if wrong_at is not None:                    # and the kernel really is wrong
            self.refused(lambda: make(wrong_at), there, stop_early=False)

    def test_adx_32_bit_counter(self):
        bad = counter_32(shipped_limbs.synth_adx_mul_acc())
        self.missed_by_the_list_and_refused(lambda n: limbs(bad, n), self.SHORT + (24, 25))

    def test_adx_tail_dropped_after_two_groups(self):
        bad = drops_long_tails(shipped_limbs.synth_adx_mul_acc())
        self.missed_by_the_list_and_refused(lambda n: limbs(bad, n), self.SHORT, wrong_at=25)

    def test_lz77_32_bit_counter(self):
        bad = lz77_copy.variant("lz77_copy_ssse3", [
            ("    add     rcx, 16\n    cmp     rcx, r10\n    jb      .Lfloop",
             "    add     ecx, 16\n    nop\n    cmp     rcx, r10\n    jb      .Lfloop")])
        short = lz77_proof.verify_lz77_kernel(bad, inductive=False, dists=(16, 40), lens=(16, 40, 100, 257))
        self.assertTrue(short.verified, short.details)
        ok, why = outcome(lambda: lz77_proof.build_queries([("inductive", bad, None, ())]), stop_early=False)
        self.assertFalse(ok)
        self.assertIn(("sat", "sat"), why.values())

    def test_one_byte_out_of_bounds(self):
        bad = edited(shipped_limbs.synth_adx_mul_acc(), r"mulx r9, r10, \[rsi \+ 56\]", "mulx r9, r10, [rsi + 64]")
        ok, why = outcome(lambda: limbs(bad), stop_early=False, budget_ms=20000)
        self.assertFalse(ok)
        self.assertTrue("OUT-OF-BOUNDS" in why if isinstance(why, str) else any("bounds" in n for n in why), why)

    def test_a_loop_without_a_cut_point_is_not_a_proof(self):
        k = Kernel(shipped_limbs.synth_adx_mul_acc())
        labels = {name: at for name, at in k.labels.items() if name != ".Ltail"}
        with self.assertRaises((Reject, KeyError)):
            I.LimbProof(I.Program(k.code_bytes), labels, shipped_limbs.SHAPE, same_base=False).run()
        prog = I.Program(k.code_bytes)
        with self.assertRaisesRegex(Reject, "cut-point"):
            prog.require_cut([k.labels[".Lloop"]])
        prog.require_cut([k.labels[".Lloop"], k.labels[".Ltail"]])

    def test_a_nonlinear_step_is_not_a_crc_argument(self):
        """Checking single input bits proves nothing about a term that is not affine."""
        a, b = z.BitVecs("a b", 32)
        run = I.Obligations.__new__(I.Obligations)
        run.symbols = S.Symbols()
        for term in (a & b, a + b, a * b, z.If(z.ULT(a, b), a, b), a << (b & 31)):
            with self.assertRaisesRegex(Reject, "GF"):
                I.require_affine(S.subterms(term), run.symbols)
        I.require_affine(S.subterms((a ^ z.LShR(b, 3)) & 0xFF), run.symbols)
        texts = I.affine_queries(a ^ b, "different", 256)
        self.assertFalse(S.decide(texts)["proved"])
        self.assertTrue(S.decide(I.affine_queries((a ^ b) ^ (b ^ a), "equal", 256))["proved"])


# ---------------------------------------------------------------------------
# The match copy
# ---------------------------------------------------------------------------


class Tables(unittest.TestCase):
    def test_shuffle_controls_give_the_period(self):
        """Rows 1..31, applied the way the kernel applies them, give hist[t mod dist]."""
        rows = lz77_copy.table_rows()
        for dist in range(1, 32):
            hist = list(range(100, 100 + dist))
            want = [hist[t % dist] for t in range(32)]
            if dist < 16:
                h = lz77_copy.half_width(dist)
                x = hist[:h] + hist[dist - h:]            # the two overlapping loads
                x += [0] * (16 - len(x))
                got = [x[c & 15] if c < 0x80 else 0 for c in rows[dist]]
            else:
                lo, hi = hist[:16], hist[dist - 16:]
                ma, mb = rows[dist][:16], rows[dist][16:]
                top = [(hi[a & 15] if a < 0x80 else 0) | (lo[b & 15] if b < 0x80 else 0)
                       for a, b in zip(ma, mb)]
                got = lo + top
            self.assertEqual(got, want, dist)

    def test_steps_and_final_distances(self):
        for width in (16, 32):
            for dist, step in enumerate(lz77_copy.step_table(width)):
                if dist:
                    self.assertTrue(step % dist == 0 and width - dist < step <= width)
        for dist, row in enumerate(lz77_copy.final_distance_table()):
            for t, d in enumerate(row):
                if dist:
                    self.assertTrue(d % dist == 0 and d >= max(t, dist) and d < t + dist + (t == 0))

    def test_kernels_are_self_contained(self):
        for k in (AVX2, SSE):
            self.assertEqual(k.code_bytes[k.text_end:], lz77_copy.table_bytes())
            self.assertEqual(k.text_end % 32, 0)
            names = {X.MNEMONIC[i.mnemonic] for i in
                     iced.Decoder(64, k.code_bytes[:k.text_end], ip=0)}
            self.assertFalse(names & {"CALL", "PUSH", "POP", "SYSCALL", "INT"})
        legacy = [i for i in iced.Decoder(64, SSE.code_bytes[:SSE.text_end], ip=0)]
        self.assertTrue(all(i.encoding == iced.EncodingKind.LEGACY for i in legacy))


MUTANTS = {
    # name: (family, edits, table patch, dists, lens)
    "broadcast reads the wrong byte": ("lz77_copy_avx2", [
        ("vpbroadcastb ymm0, byte ptr [rax]", "vpbroadcastb ymm0, byte ptr [rax + 1]")], None, (1,), (64,)),
    "broadcast of a word for dist 1": ("lz77_copy_avx2", [
        ("vpbroadcastb ymm0, byte ptr [rax]", "vpbroadcastw ymm0, word ptr [rax]")], None, (1,), (64,)),
    "store one byte past dst+len (period path)": ("lz77_copy_avx2", [
        ("    lea     r10, [rdx - 32]\n    xor     r11d, r11d", "    lea     r10, [rdx - 31]\n    xor     r11d, r11d")],
        None, (3,), (64, 65)),
    "store one byte past dst+len (far path)": ("lz77_copy_avx2", [
        ("    lea     r10, [rdx - 32]\n    xor     ecx, ecx", "    lea     r10, [rdx - 31]\n    xor     ecx, ecx")],
        None, (40,), (64,)),
    "load one byte before dst-dist": ("lz77_copy_avx2", [
        ("vmovdqu xmm1, xmmword ptr [rdi - 16]", "vmovdqu xmm1, xmmword ptr [rdi - 17]")], None, (16,), (32,)),
    "far load shifted by one": ("lz77_copy_avx2", [
        (".Lfloop:\n    vmovdqu ymm0, ymmword ptr [rax + rcx]", ".Lfloop:\n    vmovdqu ymm0, ymmword ptr [rax + rcx + 1]")],
        None, (64,), (64,)),
    "missing vzeroupper": ("lz77_copy_avx2", [
        ("    vmovdqu ymmword ptr [rdi + r10], ymm1\n    vzeroupper\n", "    vmovdqu ymmword ptr [rdi + r10], ymm1\n")],
        None, (3,), (64,)),
    "callee-saved register as scratch": ("lz77_copy_avx2", [
        ("    lea     r10, [rdx - 32]\n    xor     ecx, ecx", "    lea     r10, [rdx - 32]\n    mov     rbx, rdx\n    xor     ecx, ecx")],
        None, (40,), (64,)),
    "wrong step table entry": ("lz77_copy_avx2", [], lambda code, t: code.__setitem__(
        t + lz77_copy.STEP32_OFF + 3, 31), (3,), (64, 100)),
    "wrong shuffle control byte": ("lz77_copy_avx2", [], lambda code, t: code.__setitem__(
        t + 5 * 32 + 7, 1), (5,), (64,)),
    "final distance table says zero": ("lz77_copy_avx2", [], lambda code, t: code.__setitem__(
        t + lz77_copy.D16_OFF + 3 * 16, 0), (3,), (16,)),
    "period path taken too early": ("lz77_copy_avx2", [
        ("    cmp     rdx, 64\n    jb      .Lnear16", "    cmp     rdx, 32\n    jb      .Lnear16")], None, (3,), (33, 40)),
    "cmova turned into cmovb": ("lz77_copy_avx2", [("cmova   r9, rcx", "cmovb   r9, rcx")], None, (3,), (16, 20)),
    "aligned load": ("lz77_copy_avx2", [
        (".Lfloop:\n    vmovdqu ymm0, ymmword ptr [rax + rcx]", ".Lfloop:\n    vmovdqa ymm0, ymmword ptr [rax + rcx]")],
        None, (64,), (64,)),
    "write below the stack pointer": ("lz77_copy_avx2", [
        ("    mov     rax, rdi\n    sub     rax, rsi\n", "    mov     qword ptr [rsp - 8], rdi\n    mov     rax, rdi\n    sub     rax, rsi\n")],
        None, (3,), (8,)),
    "push and pop": ("lz77_copy_avx2", [
        ("    mov     rax, rdi\n    sub     rax, rsi\n", "    push    rbx\n    pop     rbx\n    mov     rax, rdi\n    sub     rax, rsi\n")],
        None, (3,), (8,)),
    "pair loads both before storing": ("lz77_copy_avx2", [
        ("    vmovdqu xmmword ptr [rdi], xmm0\n    vmovdqu xmm1, xmmword ptr [rax + rdx - 16]\n",
         "    vmovdqu xmm1, xmmword ptr [rax + rdx - 16]\n    vmovdqu xmmword ptr [rdi], xmm0\n")], None, (16,), (31,)),
    "byte loop does not advance its source": ("lz77_copy_avx2", [
        ("    mov     byte ptr [rdi], cl\n    inc     rax\n", "    mov     byte ptr [rdi], cl\n")], None, (3,), (9,)),
    "dist == 0 not filtered": ("lz77_copy_avx2", [
        ("    test    rsi, rsi\n    jz      .Lret\n", "")], None, (0,), (8, 64)),
    "imul in the address computation": ("lz77_copy_avx2", [
        ("    mov     r9, rsi\n    shl     r9, 5\n    vinserti128", "    imul    r9, rsi, 32\n    vinserti128")],
        None, (3,), (64,)),
    "legacy instruction with an aligned table operand": ("lz77_copy_ssse3", [
        ("    movdqu  xmm2, xmmword ptr [r8 + r9]\n    pshufb  xmm0, xmm2\n", "    pshufb  xmm0, xmmword ptr [r8 + r9]\n")],
        None, (3,), (16, 40)),
    "sse byte loop off by one": ("lz77_copy_ssse3", [
        ("    lea     r10, [rdx - 16]\n    xor     ecx, ecx", "    lea     r10, [rdx - 15]\n    xor     ecx, ecx")],
        None, (20,), (16, 40)),
}


class Copies(unittest.TestCase):
    def test_bounded_grid_named_in_the_task(self):
        """dist 1..33 and len 0,1,7,15,16,17,31,32,33,64,65, both bases, both solvers."""
        for k in (AVX2, SSE):
            r = lz77_proof.verify_lz77_kernel(k, inductive=False, dists=tuple(range(0, 34)),
                                              lens=lz77_proof.SECOND_LENS)
            self.assertTrue(r.verified, r.details)
            self.assertEqual((r.bitwuzla_status, r.z3_status), ("unsat", "unsat"))
            self.assertEqual(r.details["queries"], 34)

    def test_induction_on_a_sample_of_cases(self):
        """Of both kernels. The whole one of the SSE kernel is in `EveryLength`, the one of the AVX2 kernel is made for the plugin."""
        for k, cases in ((AVX2, (None, 0, 1, 3, 16, 31)), (SSE, (None, 0, 1, 7))):
            tasks = [("inductive", k, d, ()) for d in cases] + [("cases", k, None, ())]
            out = S.decide(lz77_proof.build_queries(tasks, S.workers(2)), stop_early=False)
            self.assertTrue(out["proved"], (k.symbol, out["failed"]))
            self.assertGreater(out["queries"], 800)

    def test_every_mutant_is_refused(self):
        for name, (family, edits, patch, dists, lens) in MUTANTS.items():
            with self.subTest(name):
                try:
                    mutant = lz77_copy.variant(family, edits, patch)
                    result = lz77_proof.verify_lz77_kernel(mutant, inductive=False, dists=dists, lens=lens)
                except Reject:
                    continue
                self.assertFalse(result.verified, name)
                self.assertNotEqual((result.bitwuzla_status, result.z3_status), ("unsat", "unsat"))

    def test_registers_start_symbolic(self):
        """C1: a kernel that reads a scratch register it never wrote is refused."""
        bad = lz77_copy.variant("lz77_copy_avx2", [(".Lpow2:\n    mov     ecx, 32\n", ".Lpow2:\n")])
        result = lz77_proof.verify_lz77_kernel(bad, inductive=False, dists=(1,), lens=(64, 100))
        self.assertFalse(result.verified)
        self.assertIn("depends on data", result.details["error"])

    def test_wrong_invariant_or_missing_cut_point_proves_nothing(self):
        labels = dict(AVX2.label_offsets)
        labels[".Lfloop"] = labels[".Lpair"]                  # the far loop is no longer cut
        shifted = lz77_copy.CodecKernel(**{**AVX2.__dict__, "label_offsets": labels})
        prog = lz77_proof.Program(shifted.code_bytes, shifted.text_end)
        with self.assertRaisesRegex(Reject, "cut-point"):
            lz77_proof.Context(shifted, prog, None, "far")


# ---------------------------------------------------------------------------
# AnTT
# ---------------------------------------------------------------------------


class Antt(unittest.TestCase):
    def test_only_a_clean_verdict_is_accepted(self):
        """An axiom, a hole or a file that was not read to its end is a rejection, whatever the numbers in front of it say."""
        good = "Pkg/Mod.antt: 1 declaration(s) admitted, 0 rejected, 0 with holes"
        said = lambda text: antt_runner.parse_antt_verdicts(text + "\n", "Pkg")  # noqa: E731
        self.assertEqual(said(good), {"Mod": (1, 0, 0)})
        for note in (", 1 axiom", "; stopped before the end of the file", "; something new"):
            self.assertEqual(said(good + note)["Mod"][1], 1, note)
        self.assertEqual(said(good + "\nantt-project.json: AxiomNotAccepted"), {})

    @unittest.skipUnless(antt_runner.available(), "no AnTT here")
    def test_what_it_refuses_and_what_it_proves(self):
        """An axiom and a file that breaks off are refused without `antt-core`. A theorem passes with it, also with a relative cache."""
        axiom = "use X86.Init.{Nat, ◌≡◌}\naxiom bogus : (x : Nat) → x ≡ 0\npub use_bogus : (x : Nat) → x ≡ 0\nuse_bogus x = bogus x\n"
        broken = "use X86.Init.{Nat, refl, ◌≡◌}\npub ok_decl : (x : Nat) → x ≡ x\nok_decl x = refl\npub broken_tail : (\n"
        good = "use X86.Init.{Nat, refl, ◌≡◌}\npub id_eq : (x : Nat) → x ≡ x\nid_eq x = refl\n"
        with tempfile.TemporaryDirectory(dir=TOOLS.parent / "target") as td:
            cache_dir = Path(os.path.relpath(td)) / "cache"
            for name, text in (("BadAxiom", axiom), ("Trunc", broken)):
                r = antt_runner.run_antt_project("PareTrap", {name: text}, verify_core=False, cache_dir=cache_dir)
                self.assertFalse(r.passed, name)
                self.assertGreater(r.verdicts.get(name, (0, 1, 0))[1], 0, name)
            r = antt_runner.run_antt_project("PareGood", {"Good": good}, show_symbols=("Good.id_eq",), cache_dir=cache_dir)
        self.assertTrue(r.passed, (r.errors, r.core_output[:300]))
        self.assertEqual(r.axioms, "none")
        self.assertRegex(r.statement_hashes["PareGood.Good.id_eq"], r"^[0-9a-f]{64}$")


# ---------------------------------------------------------------------------
# One copy of everything
# ---------------------------------------------------------------------------


class Structure(unittest.TestCase):
    CORE = sorted((TOOLS / "pare_x86_core").glob("*.py"))

    def test_the_core_imports_nothing_above_it(self):
        """All of its files are part of the key of a proof, so nothing else may have a say in what they do. `kernel` reads ELF files for `elf.audit`, in no proof."""
        ours = {p.name for p in TOOLS.iterdir() if p.is_dir()} | {p.stem for p in TOOLS.glob("*.py")}
        for path in self.CORE:
            for node in ast.walk(ast.parse(path.read_text())):
                names = [node.module or ""] if isinstance(node, ast.ImportFrom) and not node.level else (
                    [a.name for a in node.names] if isinstance(node, ast.Import) else [])
                self.assertLessEqual({name.split(".")[0] for name in names} & ours, {"pare_x86_core", "kernel"}, path.name)

    def test_the_shared_parts_exist_once(self):
        """No second executor, solver process, feature table, unescaper or COMDAT writer."""
        marks = {"solver process": r"import bitwuzla as bz", "register file": r"^class State\b",
                 "feature table": r"\"vpclmulqdq\": \(|\(\"vpclmulqdq\", \(", "COMDAT section": r"\"axG\"",
                 "string escapes": r"0x5C if", "assembler": r"--only-section=\.text"}
        for what, mark in marks.items():
            homes = [p.name for p in self.CORE if re.search(mark, p.read_text(), re.M)]
            self.assertEqual(len(homes), 1, (what, homes))


if __name__ == "__main__":
    os.chdir(TOOLS.parent)
    unittest.main(verbosity=2)

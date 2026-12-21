"""End-to-end checks of the archive, decoded steps and linked ISA leaves."""

from hashlib import sha256
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tools import pare_loop_tv
from tools.pare_isa import backend_for_ir, backend_for_triple, leaves_for_plan
from tools.pare_isa import arm64_sail as arm, rvv_sail as rv, x86_antt as x86
from tools.pare_isa.base import ASCII, COUNT, DELIM, FIND, LUTS, SCAN, WORD
from tools.pare_tv import solver
from tools.test_pare_loop_tv import RAW

X86, ARM, RV = x86.X86AnTT(), arm.Arm64Sail(), rv.RVVSail()
VECTORS = (ARM, RV)


def reference(key, data, arg):
    if key == SCAN:
        total = 0
        out = bytearray()
        for b in data:
            total += b
            out.append(total % 256)
        return bytes(out)
    if key == DELIM:
        return data.index(arg) if arg in data else len(data)
    if key == ASCII:
        matches = [i for i, b in enumerate(data) if b & 128]
    else:
        members = {16 * h + l for h in range(16) for l in range(16) if arg[l] & arg[16 + h]}
        matches = [i for i, b in enumerate(data) if b in members]
    return len(matches) if key == COUNT else min(matches, default=len(data))


def samples(key):
    rng = random.Random(831)
    for n in range(131):
        data = rng.randbytes(n)
        arg = None
        if key == DELIM:
            arg = rng.randrange(256)
        if key in LUTS:
            arg = rng.randbytes(32)
        yield data, arg
        if key == SCAN:
            yield bytes([255]) * n, None
            continue
        for hit in (False, True):
            data = bytes(max(n - 1, 0)) + (b"\xff" if n and hit else bytes(min(1, n)))
            arg = 255 if key == DELIM else None
            if key in LUTS:
                arg = (bytes(15) + b"\x80") * 2
            yield data, arg
    for b in range(256):
        arg = b if key == DELIM else None
        if key in LUTS:
            lut = bytearray(32)
            lut[b % 16] = lut[16 + b // 16] = 1 << (b % 8)
            arg = bytes(lut)
        for pos in (0, 15, 16, 31, 32):
            yield bytes([b ^ 255]) * pos + bytes([b]) + bytes([b ^ 255]) * (32 - pos), arg


class Routing(unittest.TestCase):
    def test_routes(self):
        for backend in (X86, ARM, RV):
            triple = backend.target_triple
            self.assertIs(type(backend_for_triple(triple)), type(backend))
            self.assertEqual(backend_for_ir(f'; comment\ntarget triple = "{triple}"').spec, backend.spec)
            with self.assertRaises(ValueError):
                backend.emit_leaf("no:such_cert")
        self.assertEqual(backend_for_triple("riscv64-unknown-linux-gnu").spec, RV.spec)
        for triple in ("", "arm", "i386-unknown-linux-gnu", "x86_64-apple-darwin", "riscv32"):
            with self.assertRaises(ValueError):
                backend_for_triple(triple)
        target = f'target triple = "{X86.target_triple}"'
        for ir in ("", "; " + target, target + "\n" + target, target + "\ntarget triple = bad"):
            with self.assertRaises(ValueError):
                backend_for_ir(ir)

    def test_real_target_independent_plan(self):
        hint = dict(symbol="probe", block="loop", recommended_cert=DELIM)
        sites, info = pare_loop_tv.validate_candidates(RAW, [hint], emit_plan=True)
        self.assertEqual(info["proved_unsat"], 1, info)
        plan = dict(schema="pare.llvm.v2", input_sha256=sha256(RAW).hexdigest(), sites=sites)
        for a in (X86, ARM, RV):
            leaves = leaves_for_plan(RAW, plan, target_triple=a.target_triple)
            self.assertEqual(leaves[DELIM].arch, a.spec)
            self.assertEqual(leaves[DELIM].abi_sig, X86.emit_leaf(DELIM).abi_sig)
        raw = f'target triple = "{X86.target_triple}"\n'.encode() + RAW
        with self.assertRaises(ValueError):
            leaves_for_plan(raw, plan)
        sites, _ = pare_loop_tv.validate_candidates(raw, [hint], emit_plan=True)
        plan.update(input_sha256=sha256(raw).hexdigest(), sites=sites)
        self.assertEqual(leaves_for_plan(raw, plan)[DELIM].arch, X86.spec)
        with self.assertRaises(ValueError):
            leaves_for_plan(raw, plan, target_triple=ARM.target_triple)
        for bad in (
            hint,
            {"cert": DELIM},
            dict(sites[0], args=[]),
            dict(sites[0], tv_proof=dict(sites[0]["tv_proof"], status="unknown")),
        ):
            with self.assertRaises(ValueError):
                leaves_for_plan(raw, dict(plan, sites=[bad]))


class Archive(unittest.TestCase):
    def test_live_certificates(self):
        catalog = x86.archive.checked()
        self.assertEqual(len(catalog), 74)
        self.assertEqual(set(X86.supported_certs()), set(catalog))
        for key, c in catalog.items():
            leaf = X86.emit_leaf(key)
            self.assertEqual((leaf.trust_tier, leaf.axioms), ("dual_antt_axioms_none", "none"))
            self.assertEqual(leaf.symbol, x86.archive.symbol(c))
            self.assertEqual(leaf.machine_code.hex(), c["bytes_hex"])
            for name in ("abi_sig", "bridge_sha256", "bytes_sha256", "antt_sha256", "antt_core_sha256"):
                self.assertEqual(getattr(leaf, name), c[name])
        for code in (b"", b"\xc3\x0f", b"\xeb\xff\xc3"):
            with self.assertRaises(ValueError):
                x86.disassemble(code)

    def test_archive_audit(self):
        catalog = x86.archive.checked()
        with tempfile.TemporaryDirectory() as td:
            obj, elf = Path(td) / "leaves.o", Path(td) / "leaves.elf"
            x86.archive.emit_object(catalog.values(), obj, "rustc", weak=False)
            subprocess.run(["ld", "-e", x86.archive.symbol(catalog[DELIM]), "-o", elf, obj], check=True)
            data = elf.read_bytes()
        audited = X86.audit_elf_bytes(data, catalog)
        self.assertEqual(audited.keys(), catalog.keys())
        for key, evidence in audited.items():
            self.assertEqual(evidence["sha256"], catalog[key]["bytes_sha256"])
        corrupt = bytearray(data)
        corrupt[audited[DELIM]["offset"]] ^= 1
        with self.assertRaises(ValueError):
            X86.audit_elf_bytes(corrupt, catalog)
        with self.assertRaises(ValueError):
            X86.audit_elf_bytes(data, [DELIM])
        with self.assertRaises(ValueError):
            X86.audit_elf_bytes(data, [])


class VectorProofs(unittest.TestCase):
    def test_step_equivalence(self):
        for backend in VECTORS:
            self.assertEqual(len(backend.supported_certs()), 5 if backend is ARM else 4)
            for key in backend.supported_certs():
                with self.subTest(target=backend.target_triple, key=key):
                    leaf = backend.verify_semantics(key)
                    self.assertEqual(
                        leaf.proof_backend, "sail_arm_qf_bv" if backend is ARM else "sail_riscv_qf_bv"
                    )
                    self.assertEqual(leaf.trust_tier, "sail_semantics_qf_bv")
                    self.assertIsNone(leaf.axioms)
                    self.assertIsNone(leaf.bridge_sha256)
                    self.assertEqual(len(leaf.proofs), 2 if backend is ARM else 48)
                    self.assertTrue(all(s.endswith("bitwuzla+z3 UNSAT") for s in leaf.proofs))
                    self.assertEqual(leaf.bytes_sha256, sha256(leaf.machine_code).hexdigest())
                    archived = X86.emit_leaf(key)
                    self.assertEqual((leaf.symbol, leaf.abi_sig), (archived.symbol, archived.abi_sig))
                    words = backend.codec.decode_bytes(leaf.machine_code)
                    self.assertEqual(backend.codec.assemble(words), leaf.machine_code)
                    if backend is RV and key == DELIM:
                        self.assertEqual(
                            [i[0] for i in words[1:5]], ["vsetvli", "vle8.v", "vmseq.vx", "vfirst.m"]
                        )

    def test_fail_closed(self):
        for cls in (arm.Arm64Sail, rv.RVVSail):
            a = cls()
            with patch.object(solver, "bw", None), self.assertRaises(solver.Reject):
                a.emit_leaf(DELIM)
            with patch.object(solver, "solve", side_effect=solver.Reject("timeout")), self.assertRaises(
                solver.Reject
            ):
                a.encode_machine_code(ASCII)
            for code in (b"", b"\x00", bytes(4), b"\xff" * 4):
                with self.assertRaises(ValueError):
                    a.codec.decode_bytes(code)
            with self.assertRaises(ValueError):
                a.interpret(FIND, b"A", bytes(31))
            with self.assertRaises(ValueError):
                a.interpret(DELIM, b"", 256)
            with self.assertRaises(ValueError):
                a.interpret(ASCII, b"", vlen=512)
            with patch("shutil.which", return_value=None):
                self.assertIsNone(a.check_sail(DELIM))
                self.assertIsNone(a.run_qemu("missing"))
        with self.assertRaises(ValueError):
            RV.emit_leaf(SCAN)

    def test_differential(self):
        for backend in VECTORS:
            for key in backend.supported_certs():
                for width in backend.spec.vlens:
                    with self.subTest(key=key, vlen=width, arch=backend.target_triple):
                        for data, arg in samples(key):
                            got = backend.interpret(key, data, arg, vlen=width)
                            self.assertEqual(got, reference(key, data, arg), (data, arg))

    def test_counterexamples(self):
        for a, traps, minimum in [(ARM, arm.MUTATIONS, 10), (RV, rv.MUTATIONS, 8)]:
            self.assertGreaterEqual(len(set(traps)), minimum)
            for key, old, new in traps:
                decoded = list(a.codec.decode_bytes(a.encode_machine_code(key)))
                decoded[decoded.index(old)] = new
                bad = a.codec.assemble(decoded)
                self.assertNotEqual(bad, a.encode_machine_code(key))
                for width in a.spec.vlens:
                    with self.subTest(key=key, old=old, new=new, vlen=width):
                        expr = a.obligation(key, bad, width, width // 8)
                        # "both" emits this reason only on two SAT verdicts.
                        with self.assertRaisesRegex(solver.Reject, "^counterexample$"):
                            solver.solve("both", expr, (), 10000)

    def test_equivalent_shift(self):
        # Shift 3 places odd hits at bit 5, still in the same group of four.
        code = list(ARM.codec.decode_bytes(ARM.encode_machine_code(DELIM)))
        code[code.index(("shrn", 0, 0, 4))] = ("shrn", 0, 0, 3)
        expr = ARM.obligation(DELIM, ARM.codec.assemble(code), 128, 16)
        self.assertEqual(solver.solve("both", expr, (), 10000)[0], "both")

    def test_register_semantics(self):
        cpu = arm.Neon((), ASCII, b"", None, 16)
        cpu.v[30], cpu.v[31] = tuple(range(16)), (15, 16, 255, 0) * 4
        cpu.step("tbl", 0, 30, 31)
        self.assertEqual(cpu.v[0], (15, 0, 0, 0) * 4)
        cpu.step("cnt", 1, 31)
        self.assertEqual(cpu.v[1], (4, 1, 8, 0) * 4)
        cpu.step("eor", 2, 30, 30)
        self.assertEqual(cpu.v[2], (0,) * 16)
        cpu.step("cmgt", 3, 2, 31)
        self.assertEqual(cpu.v[3], (0, 0, 255, 0) * 4)
        cpu.step("umaxv", 4, 31)
        self.assertEqual(cpu.v[4], (255,) + (0,) * 15)
        cpu.step("clz", 4, 31)
        self.assertEqual(cpu.x[4], 64)
        for lanes in (16, 32):
            cpu = rv.RVV((), ASCII, b"", None, lanes)
            cpu.x[3] = 3
            cpu.step("vsetvli", 4, 3)
            cpu.v[1], cpu.v[2] = tuple(range(lanes)), (lanes - 1, lanes, 255) + (5,) * (lanes - 3)
            cpu.step("vrgather.vv", 3, 1, 2)
            self.assertEqual(cpu.v[3][:3], (lanes - 1, 0, 0))
            cpu.step("vslideup.vi", 2, 1, 1)
            self.assertEqual(cpu.v[2][:4], (lanes - 1, 0, 1, 5))
            cpu.step("vadd.vv", 2, 1, 2)
            self.assertEqual(cpu.v[2][:4], (lanes - 1, 1, 3, 5))
            cpu.v[0] = (0xF8,) + (255,) * (lanes - 1)
            cpu.step("vfirst.m", 5, 0)
            self.assertEqual(cpu.x[5], WORD)
            cpu.step("vcpop.m", 6, 0)
            self.assertEqual(cpu.x[6], 0)
            with self.assertRaises(ValueError):
                cpu.step("vrgather.vv", 1, 1, 2)

    def test_sail_exports(self):
        for a in VECTORS:
            for key in a.supported_certs():
                for width in a.spec.vlens:
                    source = a.export_sail(key, vlen=width)
                    self.assertIn(a.emit_leaf(key).bytes_sha256, source)
                    self.assertIn("function pare_" + key.split(":")[1] + "_step", source)
                    if a.external_tools()["sail"]:
                        self.assertEqual(a.check_sail(key, vlen=width).returncode, 0)


# Render independently for LLVM's integrated assemblers. The resulting ELF
# must match the Python encoder byte-for-byte, including every branch target.
def arm_asm(op, d=0, n=0, m=0, imm=0):
    def x(r):
        return "xzr" if r == 31 else f"x{r}"

    def v(r):
        return f"v{r}.16b"

    if op in ("and", "orr", "eor", "cmeq", "cmhi", "cmgt", "cmge", "cmtst", "add.16b", "sub.16b"):
        return f"{op.split('.')[0]} {v(d)}, {v(n)}, {v(m)}"
    if op in ("add", "sub", "addi", "subi", "lsr"):
        rhs = x(m) if op in ("add", "sub") else f"#{m}"
        return f"{op[:3]} {x(d)}, {x(n)}, {rhs}"
    if op in ("b", "b.cc", "cbz", "cbnz"):
        if op == "b":
            return f"b .+{4*d}"
        if op == "b.cc":
            return f"b.lo .+{4*n}"
        return f"{op} {x(d)}, .+{4*n}"
    if op in ("ldr.q", "str.q"):
        return f"{op[:3]} q{d}, [{x(n)}, #{m}]"
    if op in ("ldrb", "strb"):
        return f"{op} w{d}, [{x(n)}]"
    return {
        "ld1": f"ld1 {{{v(d)}}}, [{x(n)}]",
        "dup": f"dup {v(d)}, w{n}",
        "movi": f"movi {v(d)}, #{n}",
        "ushr": f"ushr {v(d)}, {v(n)}, #{m}",
        "tbl": f"tbl {v(d)}, {{{v(n)}}}, {v(m)}",
        "umaxv": f"umaxv b{d}, {v(n)}",
        "addv": f"addv b{d}, {v(n)}",
        "shrn": f"shrn v{d}.8b, v{n}.8h, #{m}",
        "umov.d": f"umov {x(d)}, v{n}.d[0]",
        "umov.b": f"umov w{d}, v{n}.b[{m}]",
        "rbit": f"rbit {x(d)}, {x(n)}",
        "clz": f"clz {x(d)}, {x(n)}",
        "cnt": f"cnt {v(d)}, {v(n)}",
        "ext": f"ext {v(d)}, {v(n)}, {v(m)}, #{imm}",
        "cmp": f"cmp {x(d)}, #{n}",
        "ret": "ret",
    }[op]


def rv_asm(label, pc, op, d=0, n=0, m=0):
    if op == "ret":
        return op
    if op in ("bnez", "bgez", "bltz"):
        return f"{op} x{d}, {label}{pc+n}"
    if op in ("add", "sub", "addi"):
        return f"{op} x{d}, x{n}, " + (str(m) if op == "addi" else f"x{m}")
    if op == "vsetvli":
        return f"{op} x{d}, x{n}, e8, m1, tu, mu"
    if op == "vle8.v":
        return f"{op} v{d}, (x{n})"
    if op.endswith(".m"):
        return f"{op} x{d}, v{n}"
    prefix = {"vx": "x", "vi": "", "vv": "v"}[op.split(".")[1]]
    return f"{op} v{d}, v{n}, {prefix}{m}"


def harness(a):
    """Freestanding Linux test entry. Write each result in binary to stdout."""
    text, data, expected = ["_start:"], [".data"], bytearray()
    text += ["sub sp, sp, #16"] if isinstance(a, arm.Arm64Sail) else ["addi sp,sp,-16"]
    for k, key in enumerate(a.keys):
        sym = a.emit_leaf(key).symbol
        for j, (src, arg) in enumerate(samples(key)):
            # Every case through length 130 plus selected singleton classes.
            if j >= (262 if key == SCAN else 393) and j % 41:
                continue
            label = f".Lsrc{k}_{j}"
            table = f".Llut{k}_{j}"
            data += [label + ":", ".byte " + ",".join(map(str, src or b"\x00"))]
            if key in LUTS:
                data += [table + ":", ".byte " + ",".join(map(str, arg))]
            result = reference(key, src, arg)
            chunk = result if key == SCAN else struct.pack("<Q", result)
            expected.extend(chunk)
            if isinstance(a, arm.Arm64Sail):
                text += [f"adr x0, {label}", f"mov x1, #{len(src)}"]
                if key in LUTS:
                    text.append(f"adr x2, {table}")
                if key == DELIM:
                    text.append(f"mov x2, #{arg}")
                text.append("bl " + sym)
                text += [f"adr x1, {label}"] if key == SCAN else ["str x0, [sp]", "mov x1, sp"]
                text += ["mov x0, #1", f"mov x2, #{len(chunk)}", "mov x8, #64", "svc #0"]
            else:
                text += [f"lla a0, {label}", f"li a1, {len(src)}"]
                if key in LUTS:
                    text.append(f"lla a2, {table}")
                if key == DELIM:
                    text.append(f"li a2, {arg}")
                text += ["call " + sym, "sd a0, 0(sp)", "mv a1,sp", "li a0,1", "li a2,8", "li a7,64", "ecall"]
    text += (
        ["mov x0,#0", "mov x8,#93", "svc #0"]
        if isinstance(a, arm.Arm64Sail)
        else ["li a0,0", "li a7,93", "ecall"]
    )
    return text + data, bytes(expected)


def assemble_and_link(a, folder):
    # No target sysroot or libc needed, only the pinned rustc and its LLD.
    asm = [".text", ".globl _start"]
    if isinstance(a, rv.RVVSail):
        asm += ['.attribute arch, "rv64gcv"', ".option norvc", ".option norelax"]
    for k, key in enumerate(a.keys):
        leaf = a.emit_leaf(key)
        name = leaf.symbol
        asm += [".balign 32", ".global " + name, ".hidden " + name, f".type {name}, %function", name + ":"]
        label = f".Linsn{k}_"
        for pc, insn in enumerate(a.codec.decode_bytes(leaf.machine_code)):
            asm.append(f"{label}{pc}:")
            asm.append(arm_asm(*insn) if isinstance(a, arm.Arm64Sail) else rv_asm(label, pc, *insn))
        asm.append(f".size {name}, .-{name}")
    # Also check every modeled instruction outside the nine hot paths.
    unused = (
        [
            ("cnt", 31, 30),
            ("umaxv", 0, 1),
            ("cmgt", 2, 3, 4),
            ("orr", 5, 6, 7),
            ("eor", 8, 9, 10),
            ("cmhi", 11, 12, 13),
        ]
        if isinstance(a, arm.Arm64Sail)
        else [("vslideup.vi", 1, 2, 3), ("vadd.vv", 3, 4, 5), ("bltz", 15, -2)]
    )
    for pc, insn in enumerate(unused):
        asm.append(f".Lextra{pc}:")
        asm.append(arm_asm(*insn) if isinstance(a, arm.Arm64Sail) else rv_asm(".Lextra", pc, *insn))
    extra, expected = harness(a)
    source = r"""#![feature(no_core, rustc_attrs)]
#![no_core]
#![allow(internal_features)]
#[rustc_builtin_macro]
macro_rules! global_asm { () => {} }
global_asm!(r#"
""" + "\n".join(asm + extra) + '\n"#, options(raw));\n'
    obj, elf = folder / "leaves.o", folder / "linked.elf"
    subprocess.run(
        ["rustc", "--target", a.target_triple, "--crate-type=lib", "--emit=obj", "-o", obj, "-"],
        input=source.encode(),
        check=True,
    )
    root = Path(subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip())
    lld = root / "lib/rustlib/x86_64-unknown-linux-gnu/bin/rust-lld"
    subprocess.run([lld, "-flavor", "gnu", "--no-relax", obj, "-o", elf], check=True)
    if a.codec.assemble(unused) not in elf.read_bytes():
        raise ValueError("auxiliary ISA encodings differ from LLVM")
    return elf, expected


class CrossValidation(unittest.TestCase):
    def test_independent_assembly_audit_and_emulation(self):
        for a in VECTORS:
            with self.subTest(target=a.target_triple), tempfile.TemporaryDirectory() as td:
                elf, expected = assemble_and_link(a, Path(td))
                binary = elf.read_bytes()
                audit = a.audit_elf_bytes(binary, a.keys)
                self.assertEqual(set(audit), set(a.keys))
                for key, row in audit.items():
                    off = row["offset"]
                    self.assertEqual(binary[off : off + row["size"]], a.encode_machine_code(key))
                self.assert_invalid_elf(a, binary, audit[DELIM]["offset"])
                tools = a.external_tools()
                if tools["objdump"]:
                    listing = subprocess.check_output([tools["objdump"], "-d", elf], text=True)
                    self.assertNotRegex(listing, r"\.(?:inst|word|insn|4byte)\s|<unknown>|undefined")
                    for op in (
                        ("tbl", "shrn", "clz", "ext", "addv")
                        if isinstance(a, arm.Arm64Sail)
                        else ("vsetvli", "vrgather.vv", "vfirst.m", "vcpop.m")
                    ):
                        self.assertIn(op, listing)
                if tools["qemu"]:
                    for width in a.spec.vlens:
                        output = a.run_qemu(elf, vlen=width)
                        self.assertEqual(len(output.stdout), len(expected))
                        self.assertEqual(sha256(output.stdout).digest(), sha256(expected).digest())

    def assert_invalid_elf(self, a, binary, offset):
        for i in (0, 5, 18, offset):
            bad = bytearray(binary)
            bad[i] ^= 1
            with self.assertRaises(ValueError):
                a.audit_elf_bytes(bad, a.keys)
        for bad in (b"", binary[:64], binary[:offset], binary.replace(b"__pare_", b"__fake_")):
            with self.assertRaises(ValueError):
                a.audit_elf_bytes(bad, a.keys)
        with self.assertRaises(ValueError):
            a.audit_elf_bytes(binary, [DELIM])


if __name__ == "__main__":
    unittest.main()

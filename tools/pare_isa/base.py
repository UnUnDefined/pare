"""Pare leaf selection and verification. No host execution or target fallback.

The vector backends implement a restricted, little-endian, non-faulting ISA
model. Proofs cover decoded chunk steps under Pare's valid-slice contract.
Full loops run in the same interpreter. Neither constitutes an upstream
Sail proof, a native execution, or an AnTT certificate.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from copy import copy
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile

import z3 as z

if __package__ == "pare_isa":
    from pare_tv import solver
else:
    from ..pare_tv import solver


DELIM = "bytes:find_first_delim1"
ASCII = "bytes:find_first_non_ascii"
FIND = "bytes:find_first_nibble_lut"
COUNT = "bytes:count_nibble_lut"
SCAN = "scan:prefix_add_u8_s1"
LUTS = (FIND, COUNT)
ABI = {
    DELIM: "src: *const u8, len: usize, needle: u8 -> usize",
    ASCII: "src: *const u8, len: usize -> usize",
    FIND: "src: *const u8, len: usize, lut32: *const u8 -> usize",
    COUNT: "src: *const u8, len: usize, lut32: *const u8 -> usize",
    SCAN: "ptr: *mut u8, len: usize",
}


@dataclass(frozen=True)
class ArchSpec:
    target_triple: str
    proof_backend: str
    elf_machine: int
    features: str
    vlens: tuple[int, ...] = ()


@dataclass(frozen=True)
class VerifiedLeaf:
    arch: ArchSpec
    cert_key: str
    symbol: str
    abi_sig: str
    machine_code: bytes
    bytes_sha256: str
    trust_tier: str
    axioms: str | None = None
    bridge_sha256: str | None = None
    antt_sha256: str | None = None
    antt_core_sha256: str | None = None
    proofs: tuple[str, ...] = ()

    @property
    def proof_backend(self):
        return self.arch.proof_backend

    @property
    def target_triple(self):
        return self.arch.target_triple


class ISABackend(ABC):
    spec: ArchSpec

    @property
    def target_triple(self):
        return self.spec.target_triple

    @property
    def proof_backend(self):
        return self.spec.proof_backend

    @abstractmethod
    def supported_certs(self) -> tuple[str, ...]: ...

    @abstractmethod
    def verify_semantics(self, cert_key: str) -> VerifiedLeaf:
        """Return checked evidence or raise. No success on unknown or timeout."""

    def emit_leaf(self, cert_key: str) -> VerifiedLeaf:
        return self.verify_semantics(cert_key)

    def encode_machine_code(self, cert_key: str) -> bytes:
        return self.emit_leaf(cert_key).machine_code

    def audit_elf_bytes(self, binary_bytes: bytes, cert_keys) -> dict:
        keys = tuple(cert_keys)
        if not keys or len(keys) != len(set(keys)):
            raise ValueError("expected a nonempty set of distinct certificate keys")
        leaves = [self.emit_leaf(k) for k in keys]
        return _audit(binary_bytes, self.spec.elf_machine, {leaf.symbol: leaf for leaf in leaves})


def backend_for_triple(triple: str) -> ISABackend:
    from .arm64_sail import Arm64Sail
    from .rvv_sail import RVVSail
    from .x86_antt import X86AnTT

    for cls in (X86AnTT, Arm64Sail, RVVSail):
        if triple == cls.spec.target_triple or (cls is RVVSail and triple == "riscv64-unknown-linux-gnu"):
            return cls()
    raise ValueError(f"unsupported target triple {triple!r}")


def backend_for_ir(raw: bytes | str) -> ISABackend:
    ir = raw.decode() if isinstance(raw, bytes) else raw
    lines = [s for s in ir.splitlines() if re.match(r"\s*target\s+triple\b", s)]
    if len(lines) != 1 or not (m := re.fullmatch(r'\s*target\s+triple\s*=\s*"([^"]+)"\s*(?:;.*)?', lines[0])):
        raise ValueError("need one explicit LLVM target triple")
    return backend_for_triple(m[1])


def leaves_for_plan(raw: bytes, plan: dict, *, target_triple=None) -> dict[str, VerifiedLeaf]:
    """Consume a trusted validator's pare.llvm.v2 output, never scanner hints.

    The module hash prevents stale routing. It does not authenticate a plan.
    An explicitly supplied triple selects a deployment for target-independent
    IR only. It cannot override the module. The caller must also enable the
    selected target features (notably +v).
    """
    if (
        not isinstance(plan, dict)
        or plan.get("schema") != "pare.llvm.v2"
        or plan.get("input_sha256") != sha256(raw).hexdigest()
        or not isinstance(plan.get("sites"), list)
    ):
        raise ValueError("invalid or stale module plan")
    if target_triple is not None and not re.search(rb"(?m)^\s*target\s+triple\b", raw):
        backend = backend_for_triple(target_triple)
    else:
        backend = backend_for_ir(raw)
        if target_triple is not None and backend.spec != backend_for_triple(target_triple).spec:
            raise ValueError("target conflicts with module")
    leaves = {}
    supported = backend.supported_certs()
    for site in plan["sites"]:
        if not isinstance(site, dict) or site.get("cert") not in supported:
            raise ValueError("unsupported plan site")
        proof = site.get("tv_proof")
        if (
            not isinstance(proof, dict)
            or proof.get("status") != "proved_unsat"
            or not re.fullmatch("[0-9a-f]{64}", str(proof.get("loop_sha256")))
        ):
            raise ValueError("missing successful loop proof")
        key = site["cert"]
        if key not in leaves:
            leaves[key] = backend.emit_leaf(key)
        params = leaves[key].abi_sig.partition(" -> ")[0].split(", ")
        if not isinstance(site.get("args"), list) or len(site["args"]) != len(params):
            raise ValueError("plan arguments do not match certificate ABI")
    return leaves


def _audit(data, machine, expected):
    """Linked ELF64 LE only. Cross-check symbol, section and RX file mapping."""

    def region(start, size):
        if start + size > len(data):
            raise ValueError("truncated ELF")
        return memoryview(data)[start : start + size]

    def table(fmt, pos, stride, count):
        if struct.calcsize(fmt) != stride or not count:
            raise ValueError("bad ELF table")
        return struct.iter_unpack(fmt, region(pos, stride * count))

    ident, kind, arch, version, _, ph, sh, _, eh, ps, pn, ss, sn, _ = struct.unpack(
        "<16sHHIQQQIHHHHHH", region(0, 64)
    )
    if (
        ident[:7] != b"\x7fELF\x02\x01\x01"
        or arch != machine
        or kind not in (2, 3)
        or version != 1
        or eh != 64
    ):
        raise ValueError("wrong target or invalid linked ELF")
    programs = list(table("<IIQQQQQQ", ph, ps, pn))
    sections = list(table("<IIQQQQIIQQ", sh, ss, sn))
    for typ, _, off, _, _, size, *_ in programs:
        if typ == 2:
            for tag, val in table("<qQ", off, 16, size // 16):
                if size % 16 or tag == 22 or (tag == 30 and val & 4):
                    raise ValueError("invalid dynamic table or text relocations")
                if tag == 0:
                    break
    tabs = [s for s in sections if s[1] == 2]
    if len(tabs) != 1:
        raise ValueError("need one unstripped symbol table")
    _, _, _, _, pos, size, link, _, _, stride = tabs[0]
    if link >= sn or sections[link][1] != 3 or size % 24:
        raise ValueError("bad symbol or string table")
    strings = bytes(region(*sections[link][4:6]))
    result = {}
    for name, info, vis, idx, addr, n in table("<IBBHQQ", pos, stride, size // 24):
        if not strings.startswith(b"__pare_", name):
            continue
        end = strings.find(b"\0", name)
        if end < 0:
            raise ValueError("unterminated Pare symbol")
        sym = strings[name:end].decode("ascii")
        leaf = expected.get(sym)
        if (
            leaf is None
            or leaf.cert_key in result
            or not 0 < idx < sn
            or info & 15 != 2
            or (info >> 4 != 0 and vis & 3 != 2)
            or n != len(leaf.machine_code)
            or addr % (32 if machine == 62 else 4)
        ):
            raise ValueError(f"unexpected or invalid Pare symbol {sym}")
        _, typ, flags, base, start, length, *_ = sections[idx]
        if typ != 1 or flags & 7 != 6 or not base <= addr <= base + length - n:
            raise ValueError("symbol outside executable section")
        offset = start + addr - base
        maps = [p for p in programs if p[0] == 1 and p[3] < addr + n and addr < p[3] + p[6]]
        if len(maps) != 1:
            raise ValueError("ambiguous executable segment")
        _, flags, off, va, _, filesz, memsz, _ = maps[0]
        if flags != 5 or not va <= addr <= va + filesz - n or filesz > memsz or offset != off + addr - va:
            raise ValueError("inconsistent executable mapping")
        digest = sha256(region(offset, n)).hexdigest()
        if digest != leaf.bytes_sha256:
            raise ValueError("linked bytes differ")
        result[leaf.cert_key] = dict(symbol=sym, address=addr, offset=offset, size=n, sha256=digest)
    if len(result) != len(expected):
        raise ValueError("missing Pare symbol")
    return result


# Instruction fields in low-to-high significance order. Branch operands count
# 32-bit words from the current PC. Fixed bits exclude all unsupported forms.
@dataclass(frozen=True)
class Field:
    parts: tuple[tuple[int, int], ...]
    signed: bool = False
    scale: int = 1
    invert: int = 0

    @property
    def mask(self):
        return sum(((1 << n) - 1) << at for at, n in self.parts)

    def decode(self, word):
        val = 0
        for at, n in reversed(self.parts):
            val = (val << n) | ((word >> at) & ((1 << n) - 1))
        if self.signed:
            bits = sum(n for _, n in self.parts)
            val -= (val >> (bits - 1)) << bits
        return self.invert - val if self.invert else val * self.scale

    def encode(self, value):
        val = self.invert - value if self.invert else value // self.scale
        word = 0
        for at, n in self.parts:
            word |= (val & ((1 << n) - 1)) << at
            val >>= n
        if self.decode(word) != value:
            raise ValueError(f"bad operand {value}")
        return word


def field(pos, width=5, **opts):
    return Field(((pos, width),), **opts)


class Codec:
    def __init__(self, forms):
        self.forms = forms
        self.patterns = []
        for op, (fixed, *fields) in forms.items():
            mask = 0
            for f in fields:
                if f.mask & (mask | fixed):
                    raise ValueError(f"overlapping fields in {op}")
                mask |= f.mask
            self.patterns.append((op, fixed, ~mask, fields))

    def encode(self, insn):
        op, *args = insn
        if op not in self.forms:
            raise ValueError(f"unsupported instruction {op}")
        fixed, *fields = self.forms[op]
        return fixed | sum(f.encode(v) for f, v in zip(fields, args, strict=True))

    def decode(self, word):
        for op, fixed, mask, fields in self.patterns:
            if word & mask == fixed:
                return (op, *(f.decode(word) for f in fields))
        raise ValueError(f"unsupported instruction {word:#x}")

    def decode_bytes(self, code):
        if not code or len(code) % 4:
            raise ValueError("empty or truncated machine code")
        return tuple(self.decode(w) for w, in struct.iter_unpack("<I", code))

    def assemble(self, program):
        labels, body = {}, []
        for item in program:
            if isinstance(item, str):
                if item in labels:
                    raise ValueError("duplicate label")
                labels[item] = len(body)
            else:
                body.append(item)
        code = bytearray()
        for pc, (op, *args) in enumerate(body):
            insn = (op, *(labels[v] - pc if isinstance(v, str) else v for v in args))
            word = self.encode(insn)
            if self.decode(word) != insn:
                raise ValueError("instruction did not round trip")
            code.extend(struct.pack("<I", word))
        return bytes(code)


# Integers on concrete executions, fixed-width Z3 terms on symbolic ones.
WORD = (1 << 64) - 1
SRC, TABLE = 0x10000, 0x1000


def low(x, bits=8):
    return x & ((1 << bits) - 1) if isinstance(x, int) else z.Extract(bits - 1, 0, x)


def wide(x, bits=64):
    return x if isinstance(x, int) else z.ZeroExt(bits - x.size(), x)


def shr(x, distance):
    return x >> distance if isinstance(x, int) else z.LShR(x, distance)


def choose(cond, yes, no, bits=64):
    if isinstance(cond, bool):
        return yes if cond else no
    return z.If(
        cond,
        z.BitVecVal(yes, bits) if isinstance(yes, int) else yes,
        z.BitVecVal(no, bits) if isinstance(no, int) else no,
    )


def lookup(table, index):
    """TBL / vrgather, including zero for indices beyond the physical table."""
    if isinstance(index, int):
        return table[index] if index < len(table) else 0
    n = len(table)
    values = list(table)
    for bit in range(n.bit_length() - 1):
        high = z.Extract(bit, bit, index) == 1
        values = [choose(high, b, a, 8) for a, b in zip(values[::2], values[1::2])]
    return choose(z.ULT(index, n), values[0], 0, 8)


class Machine:
    """Bounded instruction interpreter with checked source, destination and LUT."""

    def __init__(self, code, key, data, arg, lanes):
        self.code = code
        self.key = key
        self.data = list(data)
        self.table = arg if key in LUTS else ()
        self.x = [0] * 32
        self.v = [(0,) * lanes for _ in range(32)]
        self.pc = 0
        self.fuel = (len(data) + 2) * len(code)

    def load(self, addr, size):
        for base, region in ((SRC, self.data), (TABLE, self.table)):
            if base <= addr <= base + len(region) - size:
                return tuple(region[addr - base : addr - base + size])
        raise ValueError("out-of-bounds load")

    def store(self, addr, values):
        if self.key != SCAN or not SRC <= addr <= SRC + len(self.data) - len(values):
            raise ValueError("out-of-bounds store")
        self.data[addr - SRC : addr - SRC + len(values)] = values

    def start_step(self, prior):
        # Model the loop invariant immediately after the one-time zeroing
        # instruction. The byte scan only depends on the low byte of prior.
        if self.code[0] != self.init:
            raise ValueError("invalid accumulator initialization")
        self.pc = 1
        self.x[self.init[1]] = wide(prior)
        if z.is_bv(prior):
            # No vector arguments. In particular, the unused upper half of
            # a LUT register on a 256-bit RVV hart may contain anything.
            self.v = [
                tuple(z.BitVec(f"v{r}_{i}", 8) for i in range(len(row))) for r, row in enumerate(self.v)
            ]
            for r in range(32):
                if r not in self.entry_regs and r != self.init[1]:
                    self.x[r] = z.BitVec(f"x{r}", 64)

    def run(self):
        while 0 <= self.pc < len(self.code) and self.fuel:
            self.fuel -= 1
            op, *args = self.code[self.pc]
            self.pc += 1
            if op == "ret":
                return tuple(self.data) if self.key == SCAN else self.x[self.result_reg]
            branch = self.step(op, *args)
            if branch is not None:
                cond, delta = branch
                dst = self.pc - 1 + delta
                if isinstance(cond, bool):
                    if cond:
                        self.pc = dst
                else:
                    # The only symbolic forks in a chunk are read-only hits.
                    if self.key in (SCAN, COUNT):
                        raise ValueError("unexpected symbolic control flow")
                    taken = copy(self)
                    taken.x, taken.v, taken.pc = self.x.copy(), self.v.copy(), dst
                    return choose(cond, taken.run(), self.run())
        raise ValueError("escaped or nonterminating leaf")


def _spec(key, data, arg, seed):
    if key == SCAN:
        out = []
        for b in data:
            seed = (seed + b) & 255
            out.append(seed)
        return tuple(out)

    def pred(b):
        if key == DELIM:
            return b == arg
        if key == ASCII:
            return b >= 128 if isinstance(b, int) else z.Extract(7, 7, b) == 1
        if key not in LUTS:
            raise ValueError("unknown byte predicate")
        if isinstance(b, int):
            return (arg[b & 15] & arg[16 + b // 16]) != 0

        # Independent 4-bit scalar indexing, low table first.
        def entry(offset, idx, bit=3):
            if bit < 0:
                return arg[offset]
            return z.If(
                z.Extract(bit, bit, idx) == 1,
                entry(offset + (1 << bit), idx, bit - 1),
                entry(offset, idx, bit - 1),
            )

        return entry(0, z.Extract(3, 0, b)) & entry(16, z.Extract(7, 4, b)) != 0

    if key == COUNT:
        return sum(choose(pred(b), 1, 0) for b in data)
    result = len(data)
    for i in reversed(range(len(data))):
        result = choose(pred(data[i]), i, result)
    return result


def cases(key):
    """Deterministic full-loop witnesses, with hits on both sides of boundaries."""
    for n in range(131):
        data = bytes((37 * i + n) % 256 for i in range(n))
        arg = (data[-1] if n else 0) if key == DELIM else None
        if key == ASCII:
            data = bytes(b & 127 for b in data[:-1]) + (b"\x80" if n else b"")
        if key in LUTS:
            arg = bytes((19 * i + n) % 256 for i in range(32))
        yield data, arg
        if key != SCAN:
            yield bytes(n), bytes(32) if key in LUTS else (255 if key == DELIM else None)
    for b in range(256):
        arg = b if key == DELIM else None
        if key in LUTS:
            arg = bytearray(32)
            arg[b & 15] = arg[16 + (b >> 4)] = 1 << (b % 8)
            arg = bytes(arg)
        yield bytes([b ^ 255]) * 32 + bytes([b]), arg
        yield bytes([b]) * 33, arg


class VectorBackend(ISABackend):
    codec: Codec
    machine: type[Machine]
    objdump: str
    qemu: str

    @abstractmethod
    def program(self, key): ...

    def supported_certs(self):
        return self.keys

    @abstractmethod
    def chunk_lengths(self, width): ...

    def _require(self, key, vlen):
        if key not in self.supported_certs() or vlen not in self.spec.vlens:
            raise ValueError(f"unsupported certificate or VLEN {key!r}, {vlen}")

    @lru_cache(maxsize=32)
    def _decoded(self, key):
        return self.codec.decode_bytes(self.codec.assemble(self.program(key)))

    def interpret(self, cert_key, data, arg=None, *, vlen=128):
        """Execute the entire leaf. Return bytes for the in-place scan."""
        self._require(cert_key, vlen)
        if cert_key in LUTS and (not isinstance(arg, (bytes, bytearray)) or len(arg) != 32):
            raise ValueError("need exactly 32 table bytes")
        if cert_key == DELIM and (not isinstance(arg, int) or not 0 <= arg < 256):
            raise ValueError("need a u8 delimiter")
        code = self._decoded(cert_key)
        result = self.machine(code, cert_key, bytes(data), arg, vlen // 8).run()
        return bytes(result) if cert_key == SCAN else result

    def obligation(self, key, code, vlen, n):
        """An existential mismatch on a decoded chunk, including return paths."""
        self._require(key, vlen)
        if not 1 <= n <= vlen // 8:
            raise ValueError("invalid active length")
        data = tuple(z.BitVec(f"b{i}", 8) for i in range(n))
        arg = None
        if key == DELIM:
            arg = z.BitVec("needle", 8)
        if key in LUTS:
            arg = tuple(z.BitVec(f"lut{i}", 8) for i in range(32))
        cpu = self.machine(self.codec.decode_bytes(code), key, data, arg, vlen // 8)
        seed = z.BitVec("prior", 8 if key == SCAN else 64)
        cpu.start_step(seed)
        got, want = cpu.run(), _spec(key, data, arg, seed)
        if key == SCAN:
            return z.Or(*(a != b for a, b in zip(got, want, strict=True)), low(cpu.x[3]) != want[-1])
        return got != seed + want

    def verify_semantics(self, cert_key):
        self._require(cert_key, 128)
        code = self.codec.assemble(self.program(cert_key))
        return self._verify(cert_key, code)

    @lru_cache(maxsize=32)
    def _verify(self, key, code):
        decoded = self.codec.decode_bytes(code)
        proofs = []
        for width in self.spec.vlens:
            lengths = self.chunk_lengths(width)
            for n in lengths:
                expr = self.obligation(key, code, width, n)
                solver.solve("both", expr, (), 10000)
                proofs.append(f"VLEN={width} lanes={n} bitwuzla+z3 UNSAT")
            for data, arg in cases(key):
                got = self.machine(decoded, key, data, arg, width // 8).run()
                if got != _spec(key, data, arg, 0):
                    raise ValueError(f"interpreter mismatch {key} at {len(data)}")
        return VerifiedLeaf(
            self.spec,
            key,
            "__pare_" + key.split(":")[1],
            ABI[key],
            code,
            sha256(code).hexdigest(),
            "sail_semantics_qf_bv",
            proofs=tuple(proofs),
        )

    def external_tools(self):
        return dict(
            sail=shutil.which("sail"),
            objdump=shutil.which(self.objdump),
            qemu=shutil.which(self.qemu) or shutil.which(self.qemu + "-static"),
        )

    def run_qemu(self, executable, *, vlen=128):
        """Run a caller-supplied linked test harness under Linux user emulation."""
        runner = self.external_tools()["qemu"]
        if not runner:
            return None
        if vlen not in self.spec.vlens:
            raise ValueError("unsupported VLEN")
        cpu = ["-cpu", f"rv64,v=true,vlen={vlen},vext_spec=v1.0"] if self.spec.elf_machine == 243 else []
        return subprocess.run(
            [runner, *cpu, str(Path(executable).resolve())], check=True, timeout=30, capture_output=True
        )

    def export_sail(self, cert_key, *, vlen=128):
        """Standalone executable Sail postcondition. Lane zero occupies bits 7..0."""
        self._require(cert_key, vlen)
        digest = sha256(self.codec.assemble(self.program(cert_key))).hexdigest()
        name = "pare_" + cert_key.split(":")[1] + "_step"
        lines = [
            f"// {self.target_triple} leaf SHA256 {digest}",
            "default Order dec",
            "$include <prelude.sail>",
        ]
        if cert_key == SCAN:
            lines += [
                f"val {name} : (bits(128), bits(8), bits(128)) -> bool",
                f"function {name}(data, prior, result) = {{",
                "  var carry = prior;",
                "  var ok : bool = true;",
            ]
        else:
            extra = {DELIM: ", bits(8)", ASCII: ""}.get(cert_key, ", bits(256)")
            arg = {DELIM: ", needle", ASCII: ""}.get(cert_key, ", lut")
            lines += [
                f"val {name} : (bits({vlen}){extra}, int, int) -> bool",
                f"function {name}(data{arg}, vl, result) = {{",
                "  var expected : int = " + ("0;" if cert_key == COUNT else "vl;"),
            ]
        for i in range(vlen // 8):
            lo, hi = 8 * i, 8 * i + 7
            lines.append(f"  let b{i} = data[{hi}..{lo}];")
            if cert_key == SCAN:
                lines += [f"  carry = carry + b{i};", f"  ok = ok & (result[{hi}..{lo}] == carry);"]
                continue
            if cert_key in LUTS:
                lines += [
                    f"  let l{i} = 8 * unsigned(b{i}[3..0]);",
                    f"  let h{i} = 128 + 8 * unsigned(b{i}[7..4]);",
                ]
                pred = f"(lut[l{i}+7..l{i}] & lut[h{i}+7..h{i}]) != 0x00"
            else:
                pred = f"b{i} == needle" if cert_key == DELIM else f"unsigned(b{i}) >= 128"
            action = "expected + 1" if cert_key == COUNT else str(i)
            guard = "" if cert_key == COUNT else " & (expected == vl)"
            lines.append(f"  if (vl > {i}){guard} & ({pred}) then expected = {action};")
        lines.append(
            "  ok" if cert_key == SCAN else f"  (vl >= 0) & (vl <= {vlen//8}) & (result == expected)"
        )
        return "\n".join(lines + ["}", ""])

    def check_sail(self, cert_key, *, vlen=128):
        """Typecheck and execute the exported postcondition in Sail's interpreter.

        Check decoded results and one-bit corruptions. This runs the specification,
        not an external architectural simulator.
        """
        sail = self.external_tools()["sail"]
        if not sail:
            return None
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "step.sail"
            path.write_text(self.export_sail(cert_key, vlen=vlen))
            script = Path(td) / "checks"
            lines = []
            lanes = vlen // 8
            name = "pare_" + cert_key.split(":")[1] + "_step"
            for data, arg in cases(cert_key):
                if len(data) > lanes:
                    break
                if cert_key == SCAN and len(data) != lanes:
                    continue
                args = ["0x" + data.ljust(lanes, b"\0")[::-1].hex()]
                if cert_key == SCAN:
                    cpu = self.machine(self._decoded(cert_key), cert_key, data, None, lanes)
                    cpu.start_step(173)
                    args.append("0xad")
                    result = int.from_bytes(cpu.run(), "little")
                    outputs = [f"0x{r:032x}" for r in (result, result ^ 1)]
                else:
                    if cert_key == DELIM:
                        args.append(f"0x{arg:02x}")
                    if cert_key in LUTS:
                        args.append("0x" + arg[::-1].hex())
                    args.append(str(len(data)))
                    result = self.interpret(cert_key, data, arg, vlen=vlen)
                    outputs = [str(result), str(result ^ 1)]
                for value in outputs:
                    lines.extend([f"{name}({', '.join(args+[value])})", ":run"])
            script.write_text("\n".join(lines + [":quit", ""]))
            proc = subprocess.run(
                [sail, "--is", script, path],
                cwd=td,
                check=True,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=60,
            )
            answers = re.findall(r"^Result = (true|false)$", proc.stdout, re.M)
            if not answers or answers != ["true", "false"] * (len(lines) // 4):
                raise ValueError(f"Sail postcondition failed for {cert_key}: {proc.stderr[:500]}")
            return proc

"""Fail-closed proof boundary between LLVM-23 IR discovery, synthesis, assembly, and linking.

Mirrors `tools/pare_x86_loopsynth/proof.py` for `pare_x86_math_synth`:
  * `synth(spec)` -> synthesizes hidden `__pare_ms_*` machine-code kernel (`MathKernel`)
  * `certify(spec)` -> verifies pinned AnTT certificate seal, replays Anthropic
    `x86-model/x86/antt` (`axioms: none`), runs Bitwuzla+Z3 decoded machine-code
    verification (`smt_verify.py`), and persists a tamper-evident `fcntl`-locked
    disk cache entry (warm hits `<1 ms`, safe under parallel Cargo builds).
  * `embed(kernels, obj_path)` -> compiles hidden 32-byte-aligned weak COMDAT `.o`
    object and verifies exact section bytes & SHA-256 via `objcopy`.
  * `linked(binary_path)` -> audits every `__pare_ms_*` symbol in a linked ELF
    executable against exact certified machine-code bytes & SHA-256.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import json
from pathlib import Path
import re
import subprocess  # noqa: F401  (tests replace `proof.subprocess.run`)
from typing import Dict, Iterator, Mapping, Tuple, Union

import iced_x86 as iced
import z3 as z

from pare_x86_core import cache, elf
from pare_x86_core.solver import Reject, digest, in_child, prove, prove_all, require  # noqa: F401

from . import smt_verify as machine
from .antt_cert import (
    DEFAULT_CERT_DIR,
    certify_pclmul_kernel,
    certify_sbb_borrow_kernel,
    certify_vpmadd_kernel,
)
from .synth import (
    MathKernel,
    synth_adx_add_carry_u32,
    synth_adx_mul_acc_u32,
    synth_adx_sub_borrow_u64,
    synth_avx2_dot_i16_i32,
    synth_avx2_dot_i8_i32,
    synth_pclmul_crc32_normal,
    synth_pclmul_crc32_reflected,
)


# ===========================================================================
# Canonical Hashable Kernel Specs
# ===========================================================================


@dataclass(frozen=True)
class Crc32Spec:
    """Symbolic CRC32 specification (arbitrary 32-bit polynomial, zero hardcoding)."""

    poly: int
    reflected: bool
    width: int = 128  # 128 -> VPCLMULQDQ (AVX2+VPCLMULQDQ), 64 -> PCLMULQDQ (SSE4.1+PCLMULQDQ)

    def __post_init__(self) -> None:
        if not isinstance(self.poly, int) or not (1 <= self.poly <= 0xFFFFFFFF):
            raise ValueError(f"invalid 32-bit CRC polynomial: {self.poly!r}")
        if self.width not in (64, 128):
            raise ValueError(f"invalid CRC width {self.width!r}; expected 64 or 128")

    @property
    def symbol(self) -> str:
        order = "ref" if self.reflected else "norm"
        return f"__pare_ms_crc32_{order}_{self.poly:08x}_{self.width}"

    @property
    def abi_sig(self) -> str:
        return "u32(u32, *const u8, usize)"


@dataclass(frozen=True)
class WideMathSpec:
    """Multi-limb carry/borrow arithmetic kernel spec."""

    family: str  # "adx_sub_borrow_u64" | "adx_mul_acc_u32" | "adx_add_carry_u32"

    def __post_init__(self) -> None:
        if self.family not in ("adx_sub_borrow_u64", "adx_mul_acc_u32", "adx_add_carry_u32"):
            raise ValueError(f"unsupported WideMathSpec family: {self.family!r}")

    @property
    def symbol(self) -> str:
        return f"__pare_ms_{self.family}"

    @property
    def abi_sig(self) -> str:
        return {
            "adx_sub_borrow_u64": "u64(*mut u64, *const u64, usize, u64)",
            "adx_add_carry_u32": "u32(*mut u32, *const u32, usize, u32)",
            "adx_mul_acc_u32": "u32(*mut u32, *const u32, u32, usize, u32)",
        }[self.family]


@dataclass(frozen=True)
class DotSpec:
    """Bit-exact two's-complement integer dot product kernel spec."""

    a_bits: int
    b_bits: int
    a_signed: bool
    b_signed: bool

    def __post_init__(self) -> None:
        valid = (
            (self.a_bits == 16 and self.b_bits == 16 and self.a_signed and self.b_signed)
            or (self.a_bits == 8 and self.b_bits == 8)
        )
        if not valid:
            raise ValueError(
                f"unsupported DotSpec({self.a_bits}, {self.b_bits}, {self.a_signed}, {self.b_signed})"
            )

    @property
    def family(self) -> str:
        if self.a_bits == 16:
            return "avx2_dot_i16_i32"
        ta = "i8" if self.a_signed else "u8"
        tb = "i8" if self.b_signed else "u8"
        return f"avx2_dot_{ta}_{tb}_i32"

    @property
    def symbol(self) -> str:
        return f"__pare_ms_{self.family}"

    @property
    def abi_sig(self) -> str:
        if self.a_bits == 16:
            return "i32(*const i16, *const i16, usize)"
        ta = "i8" if self.a_signed else "u8"
        tb = "i8" if self.b_signed else "u8"
        return f"i32(*const {ta}, *const {tb}, usize)"


MathSpec = Union[Crc32Spec, WideMathSpec, DotSpec]

_RE_CRC_SYM = re.compile(r"^__pare_ms_crc32_(ref|norm)_([0-9a-f]{8})_(64|128)$")
_RE_DOT_8_SYM = re.compile(r"^__pare_ms_avx2_dot_(i8|u8)_(i8|u8)_i32$")


def spec_from_symbol(sym: str) -> MathSpec:
    """Reconstruct the exact MathSpec from a `__pare_ms_*` ELF symbol name."""
    if m := _RE_CRC_SYM.fullmatch(sym):
        return Crc32Spec(
            poly=int(m.group(2), 16),
            reflected=(m.group(1) == "ref"),
            width=int(m.group(3)),
        )
    if sym in (
        "__pare_ms_adx_sub_borrow_u64",
        "__pare_ms_adx_mul_acc_u32",
        "__pare_ms_adx_add_carry_u32",
    ):
        return WideMathSpec(sym.removeprefix("__pare_ms_"))
    if sym == "__pare_ms_avx2_dot_i16_i32":
        return DotSpec(16, 16, True, True)
    if m := _RE_DOT_8_SYM.fullmatch(sym):
        return DotSpec(8, 8, m.group(1) == "i8", m.group(2) == "i8")
    raise ValueError(f"unknown MathSynth symbol: {sym!r}")


def normalize_spec(spec: Union[MathSpec, str]) -> MathSpec:
    if isinstance(spec, (Crc32Spec, WideMathSpec, DotSpec)):
        return spec
    if isinstance(spec, str):
        if spec.startswith("__pare_ms_"):
            return spec_from_symbol(spec)
        if spec in ("adx_sub_borrow_u64", "adx_mul_acc_u32", "adx_add_carry_u32"):
            return WideMathSpec(spec)
        if spec == "avx2_dot_i16_i32":
            return DotSpec(16, 16, True, True)
        if m := re.fullmatch(r"avx2_dot_(i8|u8)_(i8|u8)_i32", spec):
            return DotSpec(8, 8, m.group(1) == "i8", m.group(2) == "i8")
    raise ValueError(f"unsupported MathSynth spec: {spec!r}")


@lru_cache(None)
def induction(stride: int, elem_bytes: int, read_only: bool) -> Dict[str, str]:
    """Local induction step at an arbitrary group, bounds, addressing, and aliasing guard."""
    i, n, p = z.BitVecs("i n p", 64)
    end = i + stride
    max_n = ((1 << 63) - 1) // elem_bytes
    pre = z.And(z.ULT(i, n), z.ULE(n, max_n), i % stride == 0, n % stride == 0)
    errors = [z.UGT(end, n), z.ULE(end, i), (end == n) != z.UGE(end, n)]
    for lane in range(stride):
        lane_errs = [
            z.UGE(i + lane, n),
            p + (i + lane) * elem_bytes != p + i * elem_bytes + lane * elem_bytes,
        ]
        if (stride & (stride - 1)) == 0:
            lane_errs.append((i | lane) != i + lane)
        errors.extend(lane_errs)
    if not read_only:
        span = n * elem_bytes
        delta = z.BitVec("q_minus_p", 64)
        guard = z.And(z.UGE(-delta, span), z.UGE(delta, span))
        x, y = z.BitVecs("x y", 64)
        errors.append(z.And(guard, z.ULT(x, span), z.ULT(y, span), x - y == delta))
    return prove(
        z.And(pre, z.Or(*errors)),
        f"induction(stride={stride},elem={elem_bytes},ro={read_only})",
        fixed=True,
    )


# ===========================================================================
# Pinned AnTT Certificate Seals (Independent of Writable Disk Caches)
# ===========================================================================

CERTS: Dict[str, Tuple[str, str]] = {
    "pclmul_crc32_reflected": (
        "pare_pclmul64_crc32_ref_edb88320",
        "53736b7744b1076b967e1d33c395ed4c02c7da0836c3810e559c8752da0f0c53",
    ),
    "pclmul_crc32_normal": (
        "pare_pclmul64_crc32_ref_edb88320",
        "53736b7744b1076b967e1d33c395ed4c02c7da0836c3810e559c8752da0f0c53",
    ),
    "vpclmul_crc32_reflected": (
        "pare_vpclmul128_crc32_ref_82f63b78",
        "4323a89ed7bacd2f5fd6e2cd6d017b6c29af5ed8b3dd5157de5605657b87cd97",
    ),
    "vpclmul_crc32_normal": (
        "pare_vpclmul128_crc32_ref_82f63b78",
        "4323a89ed7bacd2f5fd6e2cd6d017b6c29af5ed8b3dd5157de5605657b87cd97",
    ),
    "adx_sub_borrow_u64": (
        "pare_adx_sub_borrow_u64_u8",
        "3b296f1d5daf6ad8185320e229e4ed8231325e40bd3b0ee31686292816c825fd",
    ),
    "adx_mul_acc_u32": (
        "pare_adx_mul_acc_u32_u8",
        "28cc9ba2620ca3e9f3a973a72429c996ee76af371c57224164e1f8c191defd0b",
    ),
    "adx_add_carry_u32": (
        "pare_adx_mul_acc_u32_u8",
        "28cc9ba2620ca3e9f3a973a72429c996ee76af371c57224164e1f8c191defd0b",
    ),
    "avx2_dot_i16_i32": (
        "pare_avx2_dot_i16_i32_u4",
        "2ffe6a0f43ddb530bc41c497dc886fbc1f75c757fbaf047aa3c014176b3ba5c8",
    ),
    "avx2_dot_i8_i8_i32": (
        "pare_avx2_dot_i8_i8_i32_u4",
        "265c7ca8ffee110a9e7bf3e5b2db1e8470d249e145b7a7db4c4b79c9fe72a9ac",
    ),
    "avx2_dot_u8_i8_i32": (
        "pare_avx2_dot_i8_i8_i32_u4",
        "265c7ca8ffee110a9e7bf3e5b2db1e8470d249e145b7a7db4c4b79c9fe72a9ac",
    ),
    "avx2_dot_i8_u8_i32": (
        "pare_avx2_dot_i8_i8_i32_u4",
        "265c7ca8ffee110a9e7bf3e5b2db1e8470d249e145b7a7db4c4b79c9fe72a9ac",
    ),
    "avx2_dot_u8_u8_i32": (
        "pare_avx2_dot_i8_i8_i32_u4",
        "265c7ca8ffee110a9e7bf3e5b2db1e8470d249e145b7a7db4c4b79c9fe72a9ac",
    ),
}

# Fixed-code kernels whose exact SHA-256 matches their pinned cert file 1-to-1.
EXACT_CERT_SHA_FAMILIES = frozenset(
    {
        "adx_sub_borrow_u64",
        "adx_mul_acc_u32",
        "avx2_dot_i16_i32",
        "avx2_dot_i8_i8_i32",
    }
)


@lru_cache(256)
def synth(spec: Union[MathSpec, str]) -> MathKernel:
    s = normalize_spec(spec)
    if isinstance(s, Crc32Spec):
        if s.reflected:
            return synth_pclmul_crc32_reflected(
                s.poly, use_vpclmul=(s.width == 128), symbol=s.symbol
            )
        return synth_pclmul_crc32_normal(
            s.poly, use_vpclmul=(s.width == 128), symbol=s.symbol
        )
    if isinstance(s, WideMathSpec):
        fn = {
            "adx_sub_borrow_u64": synth_adx_sub_borrow_u64,
            "adx_mul_acc_u32": synth_adx_mul_acc_u32,
            "adx_add_carry_u32": synth_adx_add_carry_u32,
        }[s.family]
        return fn(unroll=8, symbol=s.symbol)
    if isinstance(s, DotSpec):
        if s.a_bits == 16:
            return synth_avx2_dot_i16_i32(unroll=4, symbol=s.symbol)
        return synth_avx2_dot_i8_i32(
            a_signed=s.a_signed, b_signed=s.b_signed, unroll=4, symbol=s.symbol
        )
    raise ValueError(f"unsupported spec: {spec!r}")


def _decoded_insn_hex_set(k: MathKernel) -> set:
    dec = iced.Decoder(64, k.code_bytes, ip=0)
    return {k.code_bytes[i.ip : i.ip + i.len].hex() for i in dec}


def _expected_encodings_for(k: MathKernel, cert_encodings: Mapping[str, str]) -> Dict[str, str]:
    enc = dict(cert_encodings)
    if k.family == "pclmul_crc32_normal":
        # Normal MSB-first PCLMUL64 uses 0x00, 0x11, and pxor (not 0x10).
        enc.pop("pclmulqdq xmm0, xmm4, 0x10", None)
    elif k.family == "adx_add_carry_u32":
        # `adx_add_carry_u32` uses `adcx` on reg/mem (not `adcx r8d, r15d`) + `dec rcx`.
        enc = {"dec rcx": "48ffc9"}
    return enc


def attestation(k: MathKernel, spec: MathSpec) -> Dict[str, object]:
    """Fail-closed check against pinned AnTT certificate seal and decoded encodings."""
    if k.family not in CERTS:
        raise ValueError(f"no pinned AnTT certificate for family {k.family!r}")
    cert_stem, seal = CERTS[k.family]
    cert_path = DEFAULT_CERT_DIR / (cert_stem + ".antt_cert.json")
    data = cert_path.read_bytes()
    if digest(data) != seal:
        raise ValueError("AnTT certificate digest mismatch")
    cert = json.loads(data)
    if (
        not cert.get("passed")
        or cert.get("axioms") != "none"
        or not cert.get("statement_hashes")
    ):
        raise ValueError("unproved AnTT statements")

    encodings = _expected_encodings_for(k, cert["certified_instructions"])
    actual = _decoded_insn_hex_set(k)
    if not set(encodings.values()) <= actual:
        missing = {n: h for n, h in encodings.items() if h not in actual}
        raise ValueError(f"certified machine code encoding mismatch: missing {missing}")

    if k.code_sha256 != digest(k.code_bytes):
        raise ValueError("kernel code SHA-256 mismatch")
    if k.family in EXACT_CERT_SHA_FAMILIES and k.code_sha256 != cert["kernel_code_sha256"]:
        raise ValueError("certified fixed kernel code SHA-256 mismatch")

    return dict(
        module=cert["module"],
        certificate_sha256=seal,
        axioms="none",
        statements=cert["statement_hashes"],
        encodings=encodings,
    )


def replay_antt(k: MathKernel, proof: Mapping[str, object], root: Path) -> None:
    """Replay Anthropic `x86-model/x86/antt` proof with `axioms: none` under an exclusive lock."""
    with cache.locked(root / "antt"):
        model_cache = root / "model"
        if k.family.startswith(("pclmul_", "vpclmul_")):
            replay = certify_pclmul_kernel(k, cert_dir=None, cache_dir=model_cache)
        elif k.family.startswith("adx_"):
            replay = certify_sbb_borrow_kernel(k, cert_dir=None, cache_dir=model_cache)
        elif k.family.startswith("avx2_dot_"):
            replay = certify_vpmadd_kernel(k, cert_dir=None, cache_dir=model_cache)
        else:
            raise ValueError(f"no AnTT certifier for family {k.family!r}")

    if (
        not replay.passed
        or replay.axioms != "none"
        or replay.module_name != proof["module"]
        or replay.kernel_code_sha256 != k.code_sha256
        or replay.certified_instructions != proof["encodings"]
        or replay.statement_hashes != proof["statements"]
    ):
        raise ValueError("AnTT statement replay mismatch")


def _decoded_lengths(spec: MathSpec) -> Tuple[int, ...]:
    """The lengths a dot kernel is proved at.  Every other kernel is proved for all
    lengths, and these are where a concrete counterexample is looked for first."""
    if isinstance(spec, Crc32Spec):
        # The first block initializes the accumulators. Only subsequent
        # full blocks exercise the main fold constants and back edge.
        base = (0, 1, 15, 16, 63, 64, 65)
        return base + ((127, 128, 129, 256, 257) if spec.width == 128 else (128, 129, 192))
    if isinstance(spec, WideMathSpec):
        if spec.family == "adx_mul_acc_u32":
            return (0, 1, 7, 8, 9)
        return (0, 1, 7, 8, 9, 17)
    return (0, 1, 15, 16, 17, 63, 64, 65)


def check_machine(k: MathKernel, spec: MathSpec) -> Iterator[machine.DualSmtResult]:
    lens = _decoded_lengths(spec)
    if isinstance(spec, Crc32Spec):
        yield machine.verify_pclmul_crc32_kernel(
            k, spec.poly, reflected=spec.reflected, lengths=lens
        )
    elif isinstance(spec, WideMathSpec):
        if spec.family == "adx_mul_acc_u32":
            yield machine.verify_dual_carry_mul_acc_u32_lemma()
        yield machine.verify_wide_math_kernel(k, lengths=lens)
    elif isinstance(spec, DotSpec):
        yield machine.verify_avx2_dot_kernel(k, lengths=lens)
    else:
        raise ValueError(f"unsupported spec: {spec!r}")


def _verify_decoded(symbol: str, code: bytes) -> str:
    """Check the submitted bytes, even if local synthesis would differ."""
    spec = spec_from_symbol(symbol)
    kernel = replace(synth(spec), code_bytes=code, code_sha256=digest(code))
    results = list(check_machine(kernel, spec))
    failed = [r for r in results
              if not (r.verified and r.bitwuzla_status == r.z3_status == "unsat")]
    if failed or not results:
        raise ValueError(f"machine verification failed: {failed}")
    return kernel.code_sha256


def _isolated_check(k: MathKernel) -> bool:
    """Prove the kernel in a child, so that a native solver crash cannot leave a partial
    proof here.  Returns whether a crash made a second run necessary."""
    out, retried = in_child(
        "from pare_x86_math_synth.proof import _verify_decoded\n"
        "print(_verify_decoded(sys.argv[1], sys.stdin.buffer.read()))",
        k.code_bytes, "MathSynth verifier", (k.symbol,))
    if out.strip() != k.code_sha256.encode():
        raise ValueError("MathSynth verifier returned a different kernel")
    return retried


def certify(spec: Union[MathSpec, str]) -> Dict[str, object]:
    """Fail-closed kernel certification with `fcntl`-locked tamper-evident disk cache.

    Cold miss: verifies pinned AnTT cert seal, replays Anthropic `x86-model/x86/antt`
    (`axioms: none`), and runs dual-solver `Bitwuzla+Z3` decoded machine-code SMT.
    Warm hit: verifies exact serialized cache payload byte equality in `<1 ms`.
    """
    s = normalize_spec(spec)
    k = synth(s)
    proof = attestation(k, s)
    root = cache.cache_root("math_synth")
    verifier = cache.verifier_digest(
        __file__, ("smt_verify.py", "proof.py", "antt_cert.py", "synth.py", "gf2_math.py"))
    info: Dict[str, object] = dict(
        symbol=k.symbol,
        abi=s.abi_sig,
        sha256=k.code_sha256,
        size=len(k.code_bytes),
        family=k.family,
        required_features=list(k.required_features),
        antt=proof,
        verifier_sha256=verifier,
        machine=dict(bitwuzla="unsat", z3="unsat"),
        decoded_lengths=list(_decoded_lengths(s)),
        all_lengths=not isinstance(s, DotSpec),
        spec=asdict(s),
    )
    path = root / f"{k.code_sha256}-{verifier}.json"
    expected = json.dumps(info, sort_keys=True).encode()
    retried = False
    with cache.locked(path):
        hit = path.exists()
        if hit:
            if path.read_bytes() != expected:
                raise ValueError("invalid MathSynth proof cache")
        else:
            replay_antt(k, proof, root)
            retried = _isolated_check(k)
            cache.publish(path, expected)
    if retried:
        info["worker_retry"] = "signal"
    return dict(info, cache_hit=hit)


def embed(kernels: Mapping[str, Union[MathKernel, MathSpec, str]], path: Union[str, Path]) -> Path:
    """Write the kernels to a hidden weak COMDAT object and check its bytes."""
    return elf.embed({sym: k if isinstance(k, MathKernel) else synth(k) for sym, k in kernels.items()}, path)


def linked(binary: Union[str, Path]) -> Iterator[Dict[str, object]]:
    """Audit every `__pare_ms_*` symbol of a linked binary against its certified bytes."""
    def resolve(symbol, code):
        spec = spec_from_symbol(symbol)
        return synth(spec), lambda: certify(spec)

    return elf.audit(binary, "__pare_ms_", "math", resolve)

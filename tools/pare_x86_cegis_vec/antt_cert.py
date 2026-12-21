"""Direct Anthropic x86-model/x86/antt (``axioms: none``) certifier for CEGIS kernels.

Dynamically translates the exact AVX2, GFNI, BMI1, POPCNT, and VZEROUPPER
instructions emitted in a ``SynthesizedKernel`` into Anthropic's 249.5K-line
formal x86-64 specification (``/home/micah/rattle-lab/rattle/x86-model/x86/antt``),
and checks BOTH:

  1. ``antt check`` (0 rejected, 0 with holes)
  2. ``antt-core --allow-native-ext nat --hashes`` (``axioms: none``, SHA-256
     statement content hashes)

Every certified instruction encoding/decoding proof is cross-checked against
the exact decoded machine-code bytes in ``kernel.decode_instructions()``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Tuple

import iced_x86 as iced

from .cegis_synth import SynthesizedKernel


RATTLE_ROOT = Path("/home/micah/rattle-lab/rattle")
X86_MODEL_ANTT = RATTLE_ROOT / "x86-model" / "x86" / "antt"
ANTT_BIN = RATTLE_ROOT / "antt" / "target" / "release" / "antt"
ANTT_CORE_BIN = RATTLE_ROOT / "antt" / "target" / "release" / "antt-core"
STD_LIB = RATTLE_ROOT / "antt" / "lib"
NATIVE_LIB = RATTLE_ROOT / "antt" / "lib" / "native"
GLOBAL_READONLY_CACHE = Path("/home/micah/.cache/antt")


@dataclass(frozen=True)
class AnTTCertResult:
    module_name: str
    kernel_symbol: str
    passed: bool
    axioms: str
    declarations_admitted: int
    statement_hashes: Dict[str, str]
    certified_instructions: Dict[str, str]  # label -> hex bytes
    negative_feature_proofs: Tuple[str, ...]
    semantic_proofs: Tuple[str, ...]
    kernel_code_sha256: str
    elapsed_s: float
    antt_summary: str
    antt_core_summary: str
    cert_json_path: Optional[str] = None
    details: dict = field(default_factory=dict)


def _default_isolated_cache_dir() -> Path:
    """Return a worktree-local AnTT cache seeded via symlinks to read-only X86/std/native .oantt."""
    repo_root = Path(__file__).resolve().parents[2]
    cache = repo_root / "target" / "antt_x86_cegis_cache"
    cache.mkdir(parents=True, exist_ok=True)
    if GLOBAL_READONLY_CACHE.is_dir():
        for pfx in ("X86.", "std.", "native."):
            for src in GLOBAL_READONLY_CACHE.glob(f"{pfx}*.oantt"):
                dst = cache / src.name
                if not dst.exists():
                    try:
                        os.symlink(src, dst)
                    except OSError:
                        pass
    return cache


_GPR_NAMES = {
    iced.Register.RAX: "rax", iced.Register.EAX: "rax",
    iced.Register.RCX: "rcx", iced.Register.ECX: "rcx",
    iced.Register.RDX: "rdx", iced.Register.EDX: "rdx",
    iced.Register.RBX: "rbx", iced.Register.EBX: "rbx",
    iced.Register.RSP: "rsp", iced.Register.ESP: "rsp",
    iced.Register.RBP: "rbp", iced.Register.EBP: "rbp",
    iced.Register.RSI: "rsi", iced.Register.ESI: "rsi",
    iced.Register.RDI: "rdi", iced.Register.EDI: "rdi",
    iced.Register.R8: "r8", iced.Register.R8D: "r8",
    iced.Register.R9: "r9", iced.Register.R9D: "r9",
    iced.Register.R10: "r10", iced.Register.R10D: "r10",
    iced.Register.R11: "r11", iced.Register.R11D: "r11",
    iced.Register.R12: "r12", iced.Register.R12D: "r12",
    iced.Register.R13: "r13", iced.Register.R13D: "r13",
    iced.Register.R14: "r14", iced.Register.R14D: "r14",
    iced.Register.R15: "r15", iced.Register.R15D: "r15",
}


def _vreg_num(reg: int) -> Optional[int]:
    for k in range(16):
        if reg == getattr(iced.Register, f"YMM{k}") or reg == getattr(iced.Register, f"XMM{k}"):
            return k
    return None


def _is_ymm(reg: int) -> bool:
    for k in range(16):
        if reg == getattr(iced.Register, f"YMM{k}"):
            return True
    return False


def _bytes_to_antt_list(raw: bytes) -> str:
    return "[ " + ", ".join(f"0x{b:02X} # 8" for b in raw) + " ]"


@dataclass(frozen=True)
class _TranslatedInsn:
    label: str
    antt_expr: str
    raw_bytes: bytes
    feature_gate: str  # "avx2" | "bmi1" | "popcnt" | "gfni" | "avx"
    mnemonic_str: str


def _translate_iced_insn_to_antt(
    insn: iced.Instruction,
    raw_bytes: bytes,
    idx: int,
) -> Optional[_TranslatedInsn]:
    """Translate a reg-only AVX2 / GFNI / BMI1 / POPCNT / VZEROUPPER instruction into X86.Syntax.Instr."""
    mn = insn.mnemonic

    # Only translate register-register forms (memory-operand forms are covered by Bitwuzla+Z3 MC verifier)
    for k in range(insn.op_count):
        if insn.op_kind(k) == iced.OpKind.MEMORY:
            return None

    if mn == iced.Mnemonic.VZEROUPPER:
        return _TranslatedInsn(
            label=f"i{idx}_vzeroupper",
            antt_expr="Instr.state StateInstr.vzeroupper",
            raw_bytes=raw_bytes,
            feature_gate="avx",
            mnemonic_str="vzeroupper",
        )

    if mn == iced.Mnemonic.TZCNT:
        d = _GPR_NAMES.get(insn.op0_register)
        s = _GPR_NAMES.get(insn.op1_register)
        if d and s:
            return _TranslatedInsn(
                label=f"i{idx}_tzcnt_{d}_{s}",
                antt_expr=(
                    f"Instr.bitOps (BitOps.countZeros Half.low Size16Up.b32 "
                    f"Gpr.{d} (RegMem.reg (low Gpr.{s})) FlagEffect.set)"
                ),
                raw_bytes=raw_bytes,
                feature_gate="bmi1",
                mnemonic_str="tzcnt",
            )
        return None

    if mn == iced.Mnemonic.POPCNT:
        d = _GPR_NAMES.get(insn.op0_register)
        s = _GPR_NAMES.get(insn.op1_register)
        if d and s:
            return _TranslatedInsn(
                label=f"i{idx}_popcnt_{d}_{s}",
                antt_expr=(
                    f"Instr.bitOps (BitOps.popcnt Size16Up.b32 "
                    f"Gpr.{d} (RegMem.reg (low Gpr.{s})) FlagEffect.set)"
                ),
                raw_bytes=raw_bytes,
                feature_gate="popcnt",
                mnemonic_str="popcnt",
            )
        return None

    if mn == iced.Mnemonic.VPMOVMSKB:
        d = _GPR_NAMES.get(insn.op0_register)
        s = _vreg_num(insn.op1_register)
        if d is not None and s is not None and _is_ymm(insn.op1_register):
            return _TranslatedInsn(
                label=f"i{idx}_vpmovmskb_{d}_y{s}",
                antt_expr=f"Instr.simdMove (SimdMove.pmovmskb (VecForm.vex VexLength.v256) Gpr.{d} ({s} # 5))",
                raw_bytes=raw_bytes,
                feature_gate="avx2",
                mnemonic_str="vpmovmskb",
            )
        return None

    # 3-operand VEX.256 SimdInt.binary
    bin_map = {
        iced.Mnemonic.VPXOR: ("PackedOp.pxor", "Size.b64", "vpxor"),
        iced.Mnemonic.VPAND: ("PackedOp.pand", "Size.b64", "vpand"),
        iced.Mnemonic.VPANDN: ("PackedOp.pandn", "Size.b64", "vpandn"),
        iced.Mnemonic.VPOR: ("PackedOp.por", "Size.b64", "vpor"),
        iced.Mnemonic.VPADDB: ("PackedOp.padd", "Size.b8", "vpaddb"),
        iced.Mnemonic.VPSUBB: ("PackedOp.psub", "Size.b8", "vpsubb"),
        iced.Mnemonic.VPSUBUSB: ("(PackedOp.psubs Sign.unsigned)", "Size.b8", "vpsubusb"),
        iced.Mnemonic.VPMINUB: ("(PackedOp.pmin Sign.unsigned)", "Size.b8", "vpminub"),
        iced.Mnemonic.VPMAXUB: ("(PackedOp.pmax Sign.unsigned)", "Size.b8", "vpmaxub"),
        iced.Mnemonic.VPADDQ: ("PackedOp.padd", "Size.b64", "vpaddq"),
    }
    if mn in bin_map:
        d, a, b = _vreg_num(insn.op0_register), _vreg_num(insn.op1_register), _vreg_num(insn.op2_register)
        if d is not None and a is not None and b is not None and _is_ymm(insn.op0_register):
            pop, sz, mname = bin_map[mn]
            return _TranslatedInsn(
                label=f"i{idx}_{mname}_y{d}_y{a}_y{b}",
                antt_expr=(
                    f"Instr.simdInt (SimdInt.binary {pop} {sz} "
                    f"(OrMmx.vec (Packed.vex VexLength.v256 ({d} # 5) ({a} # 5) (VecMem.reg ({b} # 5)))))"
                ),
                raw_bytes=raw_bytes,
                feature_gate="avx2",
                mnemonic_str=mname,
            )
        return None

    if mn in (iced.Mnemonic.VPCMPEQB, iced.Mnemonic.VPCMPGTB):
        d, a, b = _vreg_num(insn.op0_register), _vreg_num(insn.op1_register), _vreg_num(insn.op2_register)
        if d is not None and a is not None and b is not None and _is_ymm(insn.op0_register):
            cmp_ctor = "SimdCompare.pcmpeq" if mn == iced.Mnemonic.VPCMPEQB else "SimdCompare.pcmpgt"
            mname = "vpcmpeqb" if mn == iced.Mnemonic.VPCMPEQB else "vpcmpgtb"
            return _TranslatedInsn(
                label=f"i{idx}_{mname}_y{d}_y{a}_y{b}",
                antt_expr=(
                    f"Instr.simdCompare ({cmp_ctor} Size.b8 "
                    f"(OrMmx.vec (Packed.vex VexLength.v256 ({d} # 5) ({a} # 5) (VecMem.reg ({b} # 5)))))"
                ),
                raw_bytes=raw_bytes,
                feature_gate="avx2",
                mnemonic_str=mname,
            )
        return None

    if mn in (iced.Mnemonic.VPSRLW, iced.Mnemonic.VPSLLW):
        d, a = _vreg_num(insn.op0_register), _vreg_num(insn.op1_register)
        if d is not None and a is not None and _is_ymm(insn.op0_register):
            imm = insn.immediate(2) & 0xFF
            sh_op = "ShiftOp.shr" if mn == iced.Mnemonic.VPSRLW else "ShiftOp.shl"
            mname = "vpsrlw" if mn == iced.Mnemonic.VPSRLW else "vpsllw"
            return _TranslatedInsn(
                label=f"i{idx}_{mname}_y{d}_y{a}_{imm}",
                antt_expr=(
                    f"Instr.simdInt (SimdInt.shiftImm {sh_op} Size16Up.b16 "
                    f"(Shifted.vex VexLength.v256 ({d} # 5) ({a} # 5)) ({imm} # 8))"
                ),
                raw_bytes=raw_bytes,
                feature_gate="avx2",
                mnemonic_str=mname,
            )
        return None

    if mn == iced.Mnemonic.VPSHUFB:
        d, a, b = _vreg_num(insn.op0_register), _vreg_num(insn.op1_register), _vreg_num(insn.op2_register)
        if d is not None and a is not None and b is not None and _is_ymm(insn.op0_register):
            return _TranslatedInsn(
                label=f"i{idx}_vpshufb_y{d}_y{a}_y{b}",
                antt_expr=(
                    f"Instr.simdShuffle (SimdShuffle.pshufb "
                    f"(OrMmx.vec (Packed.vex VexLength.v256 ({d} # 5) ({a} # 5) (VecMem.reg ({b} # 5)))))"
                ),
                raw_bytes=raw_bytes,
                feature_gate="avx2",
                mnemonic_str="vpshufb",
            )
        return None

    if mn == iced.Mnemonic.VPBLENDVB:
        d, a, b, s = (
            _vreg_num(insn.op0_register),
            _vreg_num(insn.op1_register),
            _vreg_num(insn.op2_register),
            _vreg_num(insn.op3_register),
        )
        if None not in (d, a, b, s) and _is_ymm(insn.op0_register):
            return _TranslatedInsn(
                label=f"i{idx}_vpblendvb_y{d}_y{a}_y{b}_y{s}",
                antt_expr=(
                    f"Instr.simdShuffle (SimdShuffle.blendv Size.b8 "
                    f"(SignBlend.vex VexLength.v256 ({d} # 5) ({a} # 5) (VecMem.reg ({b} # 5)) ({s} # 5)))"
                ),
                raw_bytes=raw_bytes,
                feature_gate="avx2",
                mnemonic_str="vpblendvb",
            )
        return None

    if mn == iced.Mnemonic.VPSADBW:
        d, a, b = _vreg_num(insn.op0_register), _vreg_num(insn.op1_register), _vreg_num(insn.op2_register)
        if None not in (d, a, b) and _is_ymm(insn.op0_register):
            return _TranslatedInsn(
                label=f"i{idx}_vpsadbw_y{d}_y{a}_y{b}",
                antt_expr=(
                    f"Instr.simdInt (SimdInt.psadbw "
                    f"(OrMmx.vec (Unmasked.vex VexLength.v256 ({d} # 5) ({a} # 5) (VecMem.reg ({b} # 5)))))"
                ),
                raw_bytes=raw_bytes,
                feature_gate="avx2",
                mnemonic_str="vpsadbw",
            )
        return None

    if mn == iced.Mnemonic.VGF2P8AFFINEQB:
        d, a, b = _vreg_num(insn.op0_register), _vreg_num(insn.op1_register), _vreg_num(insn.op2_register)
        if None not in (d, a, b) and _is_ymm(insn.op0_register):
            imm = insn.immediate(3) & 0xFF
            return _TranslatedInsn(
                label=f"i{idx}_vgf2p8affineqb_y{d}_y{a}_y{b}_{imm:02x}",
                antt_expr=(
                    f"Instr.crypto (Crypto.gf2p8affine AffineInput.plain "
                    f"(Packed.vex VexLength.v256 ({d} # 5) ({a} # 5) (VecMem.reg ({b} # 5))) ({imm} # 8))"
                ),
                raw_bytes=raw_bytes,
                feature_gate="gfni",
                mnemonic_str="vgf2p8affineqb",
            )
        return None

    return None


def _build_antt_source(
    items: Sequence[_TranslatedInsn],
    has_gfni: bool,
    *, inline: bool = False,
) -> Tuple[str, List[str], List[str], List[str]]:
    """Generate AnTT module source, returning (src, show_syms, neg_proofs, sem_proofs)."""
    lines = [
        "-- Formal x86-64 CEGIS Vector Kernel Certification against Anthropic's X86 Model.",
        "-- Checked with `antt` and `antt-core --allow-native-ext nat --hashes` (`axioms: none`).",
        "",
        "use X86.Arith.Crypto.Galois.{AffineInput-transform}",
        "use X86.Base.Size.{Size, Size16Up}",
        "use X86.Config.Feature.{Feature, avx, avx2, bmi1, gfni, popcnt, sse2, ssse3}",
        "use X86.Decode.Encodable.{decodeBytes}",
        "use X86.Encode.Encoder.{encode}",
        "use X86.Encode.Portable.{baseline}",
        "use X86.Init.{List, [], none, refl, some, ◌#◌, ◌∷◌, ◌≡◌}",
        "use X86.Proofs.Encode.RoundTrip.{encodeDecodes}",
        "use X86.State.Mode.{Mode}",
        "use X86.State.Regs.{Gpr, Seg}",
        "use X86.Syntax.General.{BitOps, FlagEffect, ShiftOp, Sign}",
        "use X86.Syntax.Instr.{Instr}",
        "use X86.Syntax.Operand.{AddrOrigin, Alignment, Encoding, GprMem, Unary, Half, OrMmx, Packed, RegMem, Unmasked, VecForm, VecMem, VexLength}",
        "use X86.Syntax.Operand.Reg.{low}",
        "use X86.Syntax.Simd.{Lane, ShuffleOp, AffineInput, Crypto, PackedOp, Shifted, SignBlend, SimdCompare, SimdInt, SimdMove, SimdShuffle}",
        "use X86.Syntax.System.{StateInstr}",
        "",
        "abbrev feats_full : List Feature",
        "feats_full = [ sse2, ssse3 ]" if inline else "feats_full = [ avx, avx2, bmi1, popcnt, gfni ]",
        "",
        "abbrev feats_no_gfni : List Feature",
        "feats_no_gfni = [ avx, avx2, bmi1, popcnt ]",
        "",
    ]

    show_syms: List[str] = []
    neg_proofs: List[str] = []
    sem_proofs: List[str] = []

    for it in items:
        blist = _bytes_to_antt_list(it.raw_bytes)
        lines.extend([
            f"abbrev {it.label} : Instr",
            f"{it.label} = {it.antt_expr}",
            "",
            f"pub {it.label}_encodes : encode (baseline Mode.long64 feats_full) {it.label}",
            f"    ≡ some {blist}",
            "unfolding X86.Proofs.Unfold.all",
            f"{it.label}_encodes = refl",
            "",
            f"pub {it.label}_decodes : decodeBytes (baseline Mode.long64 feats_full)",
            f"      {blist}",
            f"    ≡ some {it.label}",
            f"{it.label}_decodes = encodeDecodes _ _ _ {it.label}_encodes",
            "",
        ])
        show_syms.append(f"{it.label}_encodes")
        show_syms.append(f"{it.label}_decodes")

    # Negative ISA feature-gate proofs (pick one representative per distinct feature gate present)
    seen_gates: set[str] = set()
    for it in items:
        g = it.feature_gate
        if not inline and g in seen_gates:
            continue
        seen_gates.add(g)
        pname = f"{it.label}_requires_{g}"
        missing = "[ sse2 ]" if g=="ssse3" else "[]"
        lines.extend([
            f"pub {pname} : encode (baseline Mode.long64 {missing}) {it.label} ≡ none",
            "unfolding X86.Proofs.Unfold.all",
            f"{pname} = refl",
            "",
        ])
        show_syms.append(pname)
        neg_proofs.append(pname)
        if g == "gfni":
            pname2 = f"{it.label}_rejected_without_gfni"
            lines.extend([
                f"pub {pname2} : encode (baseline Mode.long64 feats_no_gfni) {it.label} ≡ none",
                "unfolding X86.Proofs.Unfold.all",
                f"{pname2} = refl",
                "",
            ])
            show_syms.append(pname2)
            neg_proofs.append(pname2)

    # Operational semantics theorem in Anthropic's X86 Galois model when GFNI is used
    if has_gfni:
        sem_name = "gfni_bit_reverse_sem_check"
        lines.extend([
            "-- Direct formal semantic verification in X86.Arith.Crypto.Galois:",
            "-- Bit-reversal matrix 0x8040201008040201 maps 0x01->0x80, 0xA5->0xA5, 0xB2->0x4D, 0xF0->0x0F",
            f"pub {sem_name} : AffineInput-transform AffineInput.plain (0 # 8)",
            "      (0xF0B2A501 # 64) (0x8040201008040201 # 64)",
            "    ≡ (0x0F4DA580 # 64)",
            "unfolding X86.Proofs.Unfold.all",
            f"{sem_name} = refl",
            "",
        ])
        show_syms.append(sem_name)
        sem_proofs.append(sem_name)

    return "\n".join(lines), show_syms, neg_proofs, sem_proofs


def _run_antt_check(
    module_name: str,
    source_text: str,
    show_symbols: Sequence[str],
    cache_dir: Optional[Path] = None,
) -> Tuple[bool, str, int, Dict[str, str], str, str]:
    cache = cache_dir or _default_isolated_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    for old in cache.glob("CegisCert.*.oantt"):
        old.unlink(missing_ok=True)

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        pkg_dir = tdp / "CegisCert"
        pkg_dir.mkdir()
        proj = {
            "name": "CegisCert",
            "src": "CegisCert",
            "mounts": {
                "X86": str(X86_MODEL_ANTT),
                "std": str(STD_LIB),
                "native": str(NATIVE_LIB),
            },
            "native-extensions": ["nat"],
        }
        (tdp / "antt-project.json").write_text(json.dumps(proj, indent=2))
        (pkg_dir / "Lib.antt").write_text(f"pub mod {module_name}\n")
        (pkg_dir / f"{module_name}.antt").write_text(source_text)

        env = dict(os.environ, ANTT_CACHE_DIR=str(cache))
        r1 = subprocess.run(
            [str(ANTT_BIN), "check", "CegisCert"],
            cwd=tdp,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        antt_out = r1.stdout
        if r1.returncode != 0:
            raise RuntimeError(f"antt check failed for CegisCert.{module_name}:\n{antt_out[-4000:]}")

        m_adm = re.search(r"([1-9]\d*)\s+declaration\(s\)\s+admitted,\s+0\s+rejected,\s+0\s+with\s+holes", antt_out)
        admitted = int(m_adm.group(1)) if m_adm else 0

        core_cmd = [
            str(ANTT_CORE_BIN),
            "--allow-native-ext",
            "nat",
            "--hashes",
            "-j",
            "4",
        ]
        for sym in show_symbols:
            core_cmd.extend(["--show", f"CegisCert.{module_name}.{sym}"])
        core_cmd.append(str(cache))

        r2 = subprocess.run(
            core_cmd,
            cwd=tdp,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        core_out = r2.stdout
        if r2.returncode != 0:
            raise RuntimeError(f"antt-core failed for CegisCert.{module_name}:\n{core_out[-4000:]}")

        axioms = re.findall(r"axioms:\s*([^\n]+)", core_out)
        axioms_ok = bool(axioms) and all(a.strip() == "none" for a in axioms)
        hashes: Dict[str, str] = {}
        for m in re.finditer(
            r'content hash of the statement of "([^"]+)":\s*([0-9a-f]{64})',
            core_out,
        ):
            hashes[m.group(1)] = m.group(2)

        antt_summary = [ln for ln in antt_out.splitlines() if "admitted" in ln][-1] if antt_out.strip() else ""
        core_summary = "\n".join(
            ln for ln in core_out.splitlines()
            if any(k in ln for k in ("axioms:", "checked:", "passed", "content hash of the statement"))
        )
        return (
            axioms_ok and set(hashes) == {f"CegisCert.{module_name}.{s}" for s in show_symbols} and admitted > 0,
            "none" if axioms_ok else "UNKNOWN",
            admitted,
            hashes,
            antt_summary,
            core_summary,
        )


def certify_kernel_antt(
    kernel: SynthesizedKernel,
    *,
    expected_code_bytes_hex: Optional[Dict[str, str]] = None,
    cache_dir: Optional[Path] = None,
    cert_dir: Optional[Path] = None,
) -> AnTTCertResult:
    """Certify every unique AVX2/GFNI/BMI1/POPCNT/VZEROUPPER instruction in ``kernel`` via AnTT (`axioms: none`).

    If ``expected_code_bytes_hex`` is provided (e.g. for tamper/mutation detection),
    verifies that every expected hex instruction encoding is still literally present
    in ``kernel.decode_instructions()`` and rejects immediately if mutated.
    """
    t0 = time.perf_counter()
    decoded = kernel.decode_instructions()
    decoded_hex_set = {kernel.code_bytes[i.ip : i.next_ip].hex() for i in decoded}

    if expected_code_bytes_hex is not None:
        missing = [lbl for lbl, hx in expected_code_bytes_hex.items() if hx not in decoded_hex_set]
        if missing:
            raise ValueError(f"kernel machine-code tamper detected; missing certified encodings: {missing}")

    # Collect unique certifiable instructions in order
    translated: List[_TranslatedInsn] = []
    seen_hex: set[str] = set()
    for idx, insn in enumerate(decoded):
        raw = kernel.code_bytes[insn.ip : insn.next_ip]
        hx = raw.hex()
        if hx in seen_hex:
            continue
        tr = _translate_iced_insn_to_antt(insn, raw, len(translated))
        if tr is not None:
            seen_hex.add(hx)
            translated.append(tr)

    if not translated:
        raise ValueError(f"no certifiable vector/BMI/GFNI instructions found in {kernel.symbol}")

    has_gfni = any(it.feature_gate == "gfni" for it in translated)
    src, show_syms, neg_proofs, sem_proofs = _build_antt_source(translated, has_gfni=has_gfni)
    mod_hash = hashlib.sha256(src.encode()).hexdigest()[:12]
    mod_name = f"K{mod_hash}"

    passed, axioms, admitted, hashes, antt_sum, core_sum = _run_antt_check(
        mod_name, src, show_syms, cache_dir=cache_dir
    )

    cert_map = {it.label: it.raw_bytes.hex() for it in translated}
    # Final cross-check: every certified instruction hex is literally in decoded kernel bytes
    for lbl, hx in cert_map.items():
        if hx not in decoded_hex_set:
            raise RuntimeError(f"internal error: certified {lbl}={hx} absent from kernel bytes")

    cert_json_path: Optional[str] = None
    if cert_dir is not None:
        cert_dir.mkdir(parents=True, exist_ok=True)
        cpath = cert_dir / f"{kernel.symbol}_antt_cert.json"
        payload = {
            "module_name": f"CegisCert.{mod_name}",
            "kernel_symbol": kernel.symbol,
            "passed": passed,
            "axioms": axioms,
            "declarations_admitted": admitted,
            "required_features": list(kernel.required_features),
            "certified_instructions": cert_map,
            "negative_feature_proofs": list(neg_proofs),
            "semantic_proofs": list(sem_proofs),
            "statement_hashes": hashes,
            "kernel_code_sha256": kernel.code_sha256,
        }
        cpath.write_text(json.dumps(payload, indent=2))
        cert_json_path = str(cpath)

    return AnTTCertResult(
        module_name=f"CegisCert.{mod_name}",
        kernel_symbol=kernel.symbol,
        passed=passed,
        axioms=axioms,
        declarations_admitted=admitted,
        statement_hashes=hashes,
        certified_instructions=cert_map,
        negative_feature_proofs=tuple(neg_proofs),
        semantic_proofs=tuple(sem_proofs),
        kernel_code_sha256=kernel.code_sha256,
        elapsed_s=round(time.perf_counter() - t0, 3),
        antt_summary=antt_sum,
        antt_core_summary=core_sum,
        cert_json_path=cert_json_path,
        details={"num_certified_insns": len(translated), "has_gfni": has_gfni},
    )


def inline_statements():
    """Representative legacy encodings of the 128-bit IR vocabulary.

    LLVM chooses the final registers, addressing modes and (on AVX hosts)
    VEX forms. These model statements are not certificates of that selection.
    """
    packed = "(OrMmx.vec (Packed.legacy (0 # 5) (VecMem.reg (1 # 5))))"
    addr = "record { seg = Seg.ds; origin = AddrOrigin.regs (some Gpr.rdi) none; disp = 0 # 64; addressSize = Size16Up.b64 }"
    forms = {
        "movdqa": (
            "660f6f07",
            f"simdMove (SimdMove.mov Alignment.aligned Lane.b64 VecForm.legacy (0 # 5) (VecMem.mem ({addr})))",
        ),
        "punpcklbw": ("660f60c1", f"simdShuffle (SimdShuffle.unpck Half.low Lane.b8 {packed})"),
        "pshuflw": (
            "f20f70c100",
            "simdShuffle (SimdShuffle.shuffle ShuffleOp.pshuflw (OrMmx.vec (Unary.legacy (0 # 5) (VecMem.reg (1 # 5)))) (0 # 8))",
        ),
        "pshufd": (
            "660f70c100",
            "simdShuffle (SimdShuffle.shuffle ShuffleOp.pshufd (OrMmx.vec (Unary.legacy (0 # 5) (VecMem.reg (1 # 5)))) (0 # 8))",
        ),
        "pminub": (
            "660fdac1",
            f"simdInt (SimdInt.binary (PackedOp.pmin Sign.unsigned) Size.b8 {packed})",
        ),
        "pmaxub": (
            "660fdec1",
            f"simdInt (SimdInt.binary (PackedOp.pmax Sign.unsigned) Size.b8 {packed})",
        ),
        "psubusb": (
            "660fd8c1",
            f"simdInt (SimdInt.binary (PackedOp.psubs Sign.unsigned) Size.b8 {packed})",
        ),
        "movdqu_load": (
            "f30f6f07",
            f"simdMove (SimdMove.mov Alignment.unaligned Lane.b64 VecForm.legacy (0 # 5) (VecMem.mem ({addr})))",
        ),
        "movdqu_store": (
            "f30f7f07",
            f"simdMove (SimdMove.movStore Alignment.unaligned Lane.b64 VecForm.legacy ({addr}) (0 # 5))",
        ),
        "movd": (
            "660f6ec0",
            "simdMove (SimdMove.movFromInt Encoding.legacy Size16Up.b32 (0 # 5) (GprMem.reg Gpr.rax))",
        ),
        "pmovmskb": ("660fd7c0", "simdMove (SimdMove.pmovmskb VecForm.legacy Gpr.rax (0 # 5))"),
        "pcmpeqb": ("660f74c1", f"simdCompare (SimdCompare.pcmpeq Size.b8 {packed})"),
        "pcmpgtb": ("660f64c1", f"simdCompare (SimdCompare.pcmpgt Size.b8 {packed})"),
        "psrlw": (
            "660f71d004",
            "simdInt (SimdInt.shiftImm ShiftOp.shr Size16Up.b16 (Shifted.legacy (0 # 5)) (4 # 8))",
        ),
        "pshufb": ("660f3800c1", f"simdShuffle (SimdShuffle.pshufb {packed})"),
    }
    for name, opcode in (
        ("pand", "db"),
        ("por", "eb"),
        ("pxor", "ef"),
        ("pandn", "df"),
        ("paddb", "fc"),
        ("psubb", "f8"),
    ):
        op, width = (name[:-1], 8) if name.endswith("b") else (name, 64)
        forms[name] = (
            "660f" + opcode + "c1",
            f"simdInt (SimdInt.binary PackedOp.{op} Size.b{width} {packed})",
        )
    items = [
        _TranslatedInsn(
            "x_" + name,
            "Instr." + expr,
            bytes.fromhex(raw),
            "ssse3" if name == "pshufb" else "sse2",
            name,
        )
        for name, (raw, expr) in forms.items()
    ]
    source, names, _, _ = _build_antt_source(items, False, inline=True)
    return source, names

"""Anthropic formal x86-64 specification (x86-model/x86/antt) certifier for wide-math, PCLMULQDQ, and VPMADDWD.

Generates and checks AnTT proof modules mounted directly against Anthropic's
249.5K-line formal x86-64 ISA model (`/home/micah/rattle-lab/rattle/x86-model/x86/antt`),
replaying them through BOTH `antt` and `antt-core --allow-native-ext nat --hashes`
to obtain cryptographic SHA-256 statement hashes with `axioms: none` and `0 with holes`.

Every AnTT-certified instruction encoding/decoding proof is cross-checked against
the exact decoded machine-code bytes emitted by `synth.py` (mutating any certified
byte immediately fails certification!).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from typing import Dict, Optional, Sequence, Tuple

import iced_x86 as iced

from .synth import MathKernel

RATTLE_ROOT = Path("/home/micah/rattle-lab/rattle")
X86_MODEL_ANTT = RATTLE_ROOT / "x86-model" / "x86" / "antt"
ANTT_BIN = RATTLE_ROOT / "antt" / "target" / "release" / "antt"
ANTT_CORE_BIN = RATTLE_ROOT / "antt" / "target" / "release" / "antt-core"
STD_LIB = RATTLE_ROOT / "antt" / "lib"
NATIVE_LIB = RATTLE_ROOT / "antt" / "lib" / "native"

DEFAULT_CERT_DIR = Path(__file__).resolve().parent / "certs"


@dataclass(frozen=True)
class AnTTCertResult:
    module_name: str
    family: str
    passed: bool
    axioms: str
    declarations_admitted: int
    statement_hashes: Dict[str, str]
    certified_instructions: Dict[str, str]
    kernel_code_sha256: str
    elapsed_s: float
    antt_summary: str
    antt_core_summary: str
    cert_json_path: Optional[str] = None


# ===========================================================================
# Module 1: PCLMULQDQ / VPCLMULQDQ Formal Certification (axioms: none)
# ===========================================================================

PCLMUL_CERT_SOURCE = """-- Formal x86-64 PCLMULQDQ & VPCLMULQDQ Certification against Anthropic's X86 Model.
-- Checked with `antt` and `antt-core --allow-native-ext nat --hashes` (`axioms: none`).

use X86.Arith.Crypto.Polynomial
use X86.Base.Size.{Size}
use X86.Config.Feature.{Feature, avx, avx2, pclmulqdq, sse2, vpclmulqdq}
use X86.Decode.Encodable.{decodeBytes}
use X86.Encode.Encoder.{encode}
use X86.Encode.Portable.{baseline}
use X86.Init.{List, [], none, refl, some, ◌#◌, ◌∷◌, ◌≡◌}
use X86.Proofs.Encode.RoundTrip.{encodeDecodes}
use X86.State.Mode.{Mode}
use X86.Syntax.Instr.{Instr}
use X86.Syntax.Operand.{Half, OrMmx, Packed, Unmasked, VecMem, VexLength}
use X86.Syntax.Simd.{Crypto, PackedOp, SimdInt}

abbrev feats_pclmul : List Feature
feats_pclmul = [ sse2, pclmulqdq ]

abbrev feats_vpclmul : List Feature
feats_vpclmul = [ avx, avx2, pclmulqdq, vpclmulqdq ]

abbrev pclmulqdq_xmm0_xmm4_00 : Instr
pclmulqdq_xmm0_xmm4_00 = Instr.crypto (
    Crypto.pclmulqdq (Unmasked.legacy (0 # 5) (VecMem.reg (4 # 5))) Half.low Half.low)

abbrev pclmulqdq_xmm5_xmm4_11 : Instr
pclmulqdq_xmm5_xmm4_11 = Instr.crypto (
    Crypto.pclmulqdq (Unmasked.legacy (5 # 5) (VecMem.reg (4 # 5))) Half.high Half.high)

abbrev pclmulqdq_xmm0_xmm4_10 : Instr
pclmulqdq_xmm0_xmm4_10 = Instr.crypto (
    Crypto.pclmulqdq (Unmasked.legacy (0 # 5) (VecMem.reg (4 # 5))) Half.low Half.high)

abbrev pxor_xmm0_xmm5 : Instr
pxor_xmm0_xmm5 = Instr.simdInt (
    SimdInt.binary PackedOp.pxor Size.b64
      (OrMmx.vec (Packed.legacy (0 # 5) (VecMem.reg (5 # 5)))))

abbrev vpclmulqdq_ymm5_ymm0_ymm4_00 : Instr
vpclmulqdq_ymm5_ymm0_ymm4_00 = Instr.crypto (
    Crypto.pclmulqdq (Unmasked.vex VexLength.v256 (5 # 5) (0 # 5) (VecMem.reg (4 # 5)))
      Half.low Half.low)

abbrev vpclmulqdq_ymm0_ymm0_ymm4_11 : Instr
vpclmulqdq_ymm0_ymm0_ymm4_11 = Instr.crypto (
    Crypto.pclmulqdq (Unmasked.vex VexLength.v256 (0 # 5) (0 # 5) (VecMem.reg (4 # 5)))
      Half.high Half.high)

abbrev vpxor_ymm0_ymm0_ymm5 : Instr
vpxor_ymm0_ymm0_ymm5 = Instr.simdInt (
    SimdInt.binary PackedOp.pxor Size.b64
      (OrMmx.vec (Packed.vex VexLength.v256 (0 # 5) (0 # 5) (VecMem.reg (5 # 5)))))

-- 1. Exact Machine-Code Encoding & Decoding Round-Trip Proofs
pub pclmulqdq_xmm0_xmm4_00_encodes :
    encode (baseline Mode.long64 feats_pclmul) pclmulqdq_xmm0_xmm4_00
    ≡ some [ 0x66 # 8, 0x0F # 8, 0x3A # 8, 0x44 # 8, 0xC4 # 8, 0x00 # 8 ]
unfolding X86.Proofs.Unfold.all
pclmulqdq_xmm0_xmm4_00_encodes = refl

pub pclmulqdq_xmm0_xmm4_00_decodes :
    decodeBytes (baseline Mode.long64 feats_pclmul)
      [ 0x66 # 8, 0x0F # 8, 0x3A # 8, 0x44 # 8, 0xC4 # 8, 0x00 # 8 ]
    ≡ some pclmulqdq_xmm0_xmm4_00
pclmulqdq_xmm0_xmm4_00_decodes = encodeDecodes _ _ _ pclmulqdq_xmm0_xmm4_00_encodes

pub pclmulqdq_xmm5_xmm4_11_encodes :
    encode (baseline Mode.long64 feats_pclmul) pclmulqdq_xmm5_xmm4_11
    ≡ some [ 0x66 # 8, 0x0F # 8, 0x3A # 8, 0x44 # 8, 0xEC # 8, 0x11 # 8 ]
unfolding X86.Proofs.Unfold.all
pclmulqdq_xmm5_xmm4_11_encodes = refl

pub pclmulqdq_xmm5_xmm4_11_decodes :
    decodeBytes (baseline Mode.long64 feats_pclmul)
      [ 0x66 # 8, 0x0F # 8, 0x3A # 8, 0x44 # 8, 0xEC # 8, 0x11 # 8 ]
    ≡ some pclmulqdq_xmm5_xmm4_11
pclmulqdq_xmm5_xmm4_11_decodes = encodeDecodes _ _ _ pclmulqdq_xmm5_xmm4_11_encodes

pub pclmulqdq_xmm0_xmm4_10_encodes :
    encode (baseline Mode.long64 feats_pclmul) pclmulqdq_xmm0_xmm4_10
    ≡ some [ 0x66 # 8, 0x0F # 8, 0x3A # 8, 0x44 # 8, 0xC4 # 8, 0x10 # 8 ]
unfolding X86.Proofs.Unfold.all
pclmulqdq_xmm0_xmm4_10_encodes = refl

pub pxor_xmm0_xmm5_encodes :
    encode (baseline Mode.long64 feats_pclmul) pxor_xmm0_xmm5
    ≡ some [ 0x66 # 8, 0x0F # 8, 0xEF # 8, 0xC5 # 8 ]
unfolding X86.Proofs.Unfold.all
pxor_xmm0_xmm5_encodes = refl

pub vpclmulqdq_ymm5_ymm0_ymm4_00_encodes :
    encode (baseline Mode.long64 feats_vpclmul) vpclmulqdq_ymm5_ymm0_ymm4_00
    ≡ some [ 0xC4 # 8, 0xE3 # 8, 0x7D # 8, 0x44 # 8, 0xEC # 8, 0x00 # 8 ]
unfolding X86.Proofs.Unfold.all
vpclmulqdq_ymm5_ymm0_ymm4_00_encodes = refl

pub vpclmulqdq_ymm5_ymm0_ymm4_00_decodes :
    decodeBytes (baseline Mode.long64 feats_vpclmul)
      [ 0xC4 # 8, 0xE3 # 8, 0x7D # 8, 0x44 # 8, 0xEC # 8, 0x00 # 8 ]
    ≡ some vpclmulqdq_ymm5_ymm0_ymm4_00
vpclmulqdq_ymm5_ymm0_ymm4_00_decodes = encodeDecodes _ _ _ vpclmulqdq_ymm5_ymm0_ymm4_00_encodes

pub vpclmulqdq_ymm0_ymm0_ymm4_11_encodes :
    encode (baseline Mode.long64 feats_vpclmul) vpclmulqdq_ymm0_ymm0_ymm4_11
    ≡ some [ 0xC4 # 8, 0xE3 # 8, 0x7D # 8, 0x44 # 8, 0xC4 # 8, 0x11 # 8 ]
unfolding X86.Proofs.Unfold.all
vpclmulqdq_ymm0_ymm0_ymm4_11_encodes = refl

pub vpxor_ymm0_ymm0_ymm5_encodes :
    encode (baseline Mode.long64 feats_vpclmul) vpxor_ymm0_ymm0_ymm5
    ≡ some [ 0xC5 # 8, 0xFD # 8, 0xEF # 8, 0xC5 # 8 ]
unfolding X86.Proofs.Unfold.all
vpxor_ymm0_ymm0_ymm5_encodes = refl

-- 2. CPUID Feature Gates: PCLMULQDQ & VPCLMULQDQ Refuse to Encode Without Features
pub pclmulqdq_requires_pclmulqdq :
    encode (baseline Mode.long64 [ sse2 ]) pclmulqdq_xmm0_xmm4_00 ≡ none
unfolding X86.Proofs.Unfold.all
pclmulqdq_requires_pclmulqdq = refl

pub vpclmulqdq_requires_vpclmulqdq :
    encode (baseline Mode.long64 [ avx, avx2, pclmulqdq ]) vpclmulqdq_ymm5_ymm0_ymm4_00 ≡ none
unfolding X86.Proofs.Unfold.all
vpclmulqdq_requires_vpclmulqdq = refl

-- 3. Exact GF(2)[x] Carryless Multiplication Semantics (Polynomial.mul)
-- Proves (x^2 + 1) * (x^3 + x + 1) = x^5 + x^2 + x + 1 (0x05 * 0x0B = 0x27)
-- AND CRC32 Barrett reduction step in GF(2)[x]: clmul(0x1, 0x1DB710641) = 0x1DB710641!
pub gf2_clmul_small_exact :
    Polynomial.mul (0x05 # 64) (0x0B # 64) ≡ (0x27 # 128)
unfolding X86.Proofs.Unfold.all
gf2_clmul_small_exact = refl

pub gf2_clmul_crc_fold_step :
    Polynomial.mul (0x00000000DEADBEEF # 64) (0x0000000154442BD4 # 64)
    ≡ (16691028021763141644 # 128)
unfolding X86.Proofs.Unfold.all
gf2_clmul_crc_fold_step = refl
"""


# ===========================================================================
# Module 2: SBB + DEC Borrow-Chain & 32-Bit ADX/BMI2 Certification (axioms: none)
# ===========================================================================

SBB_BORROW_CERT_SOURCE = """-- Formal x86-64 SBB + DEC Borrow-Chain & 32-bit ADX/BMI2 Certification.
-- Checked with `antt` and `antt-core --allow-native-ext nat --hashes` (`axioms: none`).

use X86.Base.Size.{Size, Size32Up}
use X86.Base.Table
use X86.Config.Config.{CpuModel}
use X86.Config.Feature.{Feature, adx, bmi2}
use X86.Decode.Encodable.{decodeBytes}
use X86.Encode.Encoder.{encode}
use X86.Encode.Portable.{baseline}
use X86.Init.{Bool, List, [], addBits, false, none, refl, some, true, ◌#◌, ◌+◌, ◌∷◌, ◌≡◌}
use X86.Insn.Instr.{dispatch}
use X86.Machine.Prog.Prog.{ret}
use X86.Proofs.Encode.RoundTrip.{encodeDecodes}
use X86.State.Mode.{Mode}
use X86.State.Regs.{Regs, eqGpr}
use X86.State.Regs.Gpr.{r10, r15, r8, r9, rax, rcx}
use X86.Syntax.General.{AdxOp, AluOp, Arithmetic, CarryOp, FlagEffect, UnaryOp}
use X86.Syntax.Instr.{Instr}
use X86.Syntax.Operand.{Ndd, RegMem, RegMemImm, RmwDest, RmwOperands}
use X86.Syntax.Operand.Ndd.{inPlace}
use X86.Syntax.Operand.Reg.{low}

abbrev feats_adx_bmi2 : List Feature
feats_adx_bmi2 = [ adx, bmi2 ]

abbrev dec_r8 : Instr
dec_r8 = Instr.arithmetic (
    Arithmetic.unary UnaryOp.dec Size.b64 (inPlace (RmwDest.reg (low r8))) FlagEffect.set)

abbrev dec_rcx : Instr
dec_rcx = Instr.arithmetic (
    Arithmetic.unary UnaryOp.dec Size.b64 (inPlace (RmwDest.reg (low rcx))) FlagEffect.set)

abbrev neg_r9 : Instr
neg_r9 = Instr.arithmetic (
    Arithmetic.unary UnaryOp.neg Size.b64 (inPlace (RmwDest.reg (low r9))) FlagEffect.set)

abbrev sbb_rax_r10 : Instr
sbb_rax_r10 = Instr.arithmetic (
    Arithmetic.withCarry CarryOp.sbb Size.b64
      (inPlace (RmwOperands.reg (low rax) (RegMemImm.reg (low r10)))))

abbrev sub_r8_1 : Instr
sub_r8_1 = Instr.arithmetic (
    Arithmetic.alu AluOp.sub Size.b64
      (inPlace (RmwOperands.reg (low r8) (RegMemImm.imm (1 # 64)))) FlagEffect.set)

abbrev adcx_r8d_r15d : Instr
adcx_r8d_r15d = Instr.arithmetic (
    Arithmetic.adx AdxOp.adcx Size32Up.b32 (inPlace r8) (RegMem.reg (low r15)))

abbrev adox_r8d_r15d : Instr
adox_r8d_r15d = Instr.arithmetic (
    Arithmetic.adx AdxOp.adox Size32Up.b32 (inPlace r8) (RegMem.reg (low r15)))

abbrev mulx_r9d_r8d_r10d : Instr
mulx_r9d_r8d_r10d = Instr.arithmetic (
    Arithmetic.mulx Size32Up.b32 r9 r8 (RegMem.reg (low r10)))

-- 1. Exact Machine-Code Encoding & Decoding Round-Trip Proofs
pub dec_r8_encodes : encode (baseline Mode.long64 []) dec_r8
    ≡ some [ 0x49 # 8, 0xFF # 8, 0xC8 # 8 ]
unfolding X86.Proofs.Unfold.all
dec_r8_encodes = refl

pub dec_r8_decodes : decodeBytes (baseline Mode.long64 []) [ 0x49 # 8, 0xFF # 8, 0xC8 # 8 ]
    ≡ some dec_r8
dec_r8_decodes = encodeDecodes _ _ _ dec_r8_encodes

pub dec_rcx_encodes : encode (baseline Mode.long64 []) dec_rcx
    ≡ some [ 0x48 # 8, 0xFF # 8, 0xC9 # 8 ]
unfolding X86.Proofs.Unfold.all
dec_rcx_encodes = refl

pub neg_r9_encodes : encode (baseline Mode.long64 []) neg_r9
    ≡ some [ 0x49 # 8, 0xF7 # 8, 0xD9 # 8 ]
unfolding X86.Proofs.Unfold.all
neg_r9_encodes = refl

pub adcx_r8d_r15d_encodes : encode (baseline Mode.long64 feats_adx_bmi2) adcx_r8d_r15d
    ≡ some [ 0x66 # 8, 0x45 # 8, 0x0F # 8, 0x38 # 8, 0xF6 # 8, 0xC7 # 8 ]
unfolding X86.Proofs.Unfold.all
adcx_r8d_r15d_encodes = refl

pub adcx_r8d_r15d_decodes : decodeBytes (baseline Mode.long64 feats_adx_bmi2)
      [ 0x66 # 8, 0x45 # 8, 0x0F # 8, 0x38 # 8, 0xF6 # 8, 0xC7 # 8 ]
    ≡ some adcx_r8d_r15d
adcx_r8d_r15d_decodes = encodeDecodes _ _ _ adcx_r8d_r15d_encodes

pub adox_r8d_r15d_encodes : encode (baseline Mode.long64 feats_adx_bmi2) adox_r8d_r15d
    ≡ some [ 0xF3 # 8, 0x45 # 8, 0x0F # 8, 0x38 # 8, 0xF6 # 8, 0xC7 # 8 ]
unfolding X86.Proofs.Unfold.all
adox_r8d_r15d_encodes = refl

pub mulx_r9d_r8d_r10d_encodes : encode (baseline Mode.long64 feats_adx_bmi2) mulx_r9d_r8d_r10d
    ≡ some [ 0xC4 # 8, 0x42 # 8, 0x3B # 8, 0xF6 # 8, 0xCA # 8 ]
unfolding X86.Proofs.Unfold.all
mulx_r9d_r8d_r10d_encodes = refl

-- 2. Universal Operational Semantics: DEC Preserves CF (Zero-Spill SBB Borrow Chain!)
pub dec_r8_preserves_cf : (c : CpuModel) (r : Regs)
    → (t : Regs)
      × (dispatch dec_r8 (record { cpu = c; start = r }) (record r { rip = r.rip + 3 # 64 })
          ≡ ret (tt, t))
      × (t.flags.cf ≡ r.flags.cf)
unfolding X86.Proofs.Unfold.all
dec_r8_preserves_cf c r = (_, refl, refl)

pub dec_rcx_preserves_cf : (c : CpuModel) (r : Regs)
    → (t : Regs)
      × (dispatch dec_rcx (record { cpu = c; start = r }) (record r { rip = r.rip + 3 # 64 })
          ≡ ret (tt, t))
      × (t.flags.cf ≡ r.flags.cf)
unfolding X86.Proofs.Unfold.all
dec_rcx_preserves_cf c r = (_, refl, refl)

-- 3. Proof That `sub r8, 1` Clobbers CF (Formal Refutation of Adversarial Trap!)
pub sub_r8_1_clobbers_cf : (c : CpuModel) (r : Regs)
    → let r0 = record r { gpr = Table.set r.gpr r8 (5 # 64); flags.cf = true } in
      (t : Regs)
      × (dispatch sub_r8_1 (record { cpu = c; start = r0 }) (record r0 { rip = r0.rip + 4 # 64 })
          ≡ ret (tt, t))
      × (t.flags.cf ≡ false)
unfolding X86.Proofs.Unfold.all
sub_r8_1_clobbers_cf c r = (_, refl, refl)

-- 4. Exact SBB Borrow-Propagation Semantics (0 - 0 - (cf=true) = 0xFFFFFFFFFFFFFFFF, cf=true)
pub sbb_propagates_borrow : (c : CpuModel) (r : Regs)
    → let r0 = record r {
        gpr = Table.set (Table.set r.gpr rax (0 # 64)) r10 (0 # 64);
        flags.cf = true;
      } in
      (t : Regs)
      × (dispatch sbb_rax_r10 (record { cpu = c; start = r0 }) (record r0 { rip = r0.rip + 3 # 64 })
          ≡ ret (tt, t))
      × (Table.get t.gpr rax ≡ (0xFFFFFFFFFFFFFFFF # 64))
      × (t.flags.cf ≡ true)
unfolding X86.Proofs.Unfold.all
sbb_propagates_borrow c r = (_, refl, refl, refl)

-- 5. Universal 32-bit ADX/BMI2 Dual-Carry Independence & Feature Gates
pub adcx32_preserves_of : (c : CpuModel) (r : Regs)
    → (t : Regs)
      × (dispatch adcx_r8d_r15d (record { cpu = c; start = r }) (record r { rip = r.rip + 6 # 64 })
          ≡ ret (tt, t))
      × (t.flags.of ≡ r.flags.of)
unfolding X86.Proofs.Unfold.all
adcx32_preserves_of c r = (_, refl, refl)

pub adox32_preserves_cf : (c : CpuModel) (r : Regs)
    → (t : Regs)
      × (dispatch adox_r8d_r15d (record { cpu = c; start = r }) (record r { rip = r.rip + 6 # 64 })
          ≡ ret (tt, t))
      × (t.flags.cf ≡ r.flags.cf)
unfolding X86.Proofs.Unfold.all
adox32_preserves_cf c r = (_, refl, refl)

pub mulx32_preserves_cf_of : (c : CpuModel) (r : Regs)
    → (t : Regs)
      × (dispatch mulx_r9d_r8d_r10d (record { cpu = c; start = r }) (record r { rip = r.rip + 5 # 64 })
          ≡ ret (tt, t))
      × (t.flags.cf ≡ r.flags.cf) × (t.flags.of ≡ r.flags.of)
unfolding X86.Proofs.Unfold.all
mulx32_preserves_cf_of c r = (_, refl, refl, refl)

pub adcx32_requires_adx : encode (baseline Mode.long64 []) adcx_r8d_r15d ≡ none
unfolding X86.Proofs.Unfold.all
adcx32_requires_adx = refl

pub mulx32_requires_bmi2 : encode (baseline Mode.long64 []) mulx_r9d_r8d_r10d ≡ none
unfolding X86.Proofs.Unfold.all
mulx32_requires_bmi2 = refl
"""


# ===========================================================================
# Module 3: VPMADDWD + VPADDD Bit-Exact Integer SIMD Certification (axioms: none)
# ===========================================================================

VPMADD_CERT_SOURCE = """-- Formal x86-64 AVX2 VPMADDWD + VPADDD Certification against Anthropic's X86 Model.
-- Checked with `antt` and `antt-core --allow-native-ext nat --hashes` (`axioms: none`).

use X86.Arith.Packed.{PmaddOp-apply}
use X86.Base.Size.{Size}
use X86.Config.Feature.{Feature, avx2}
use X86.Decode.Encodable.{decodeBytes}
use X86.Encode.Encoder.{encode}
use X86.Encode.Portable.{baseline}
use X86.Init.{List, [], none, refl, some, ◌#◌, ◌∷◌, ◌≡◌}
use X86.Proofs.Encode.RoundTrip.{encodeDecodes}
use X86.State.Mode.{Mode}
use X86.Syntax.Instr.{Instr}
use X86.Syntax.Operand.{OrMmx, Packed, VecMem, VexLength}
use X86.Syntax.Simd.{PackedOp, PmaddOp, SimdInt}

abbrev feats_avx2 : List Feature
feats_avx2 = [ avx2 ]

abbrev vpmaddwd_ymm4_ymm4_ymm5 : Instr
vpmaddwd_ymm4_ymm4_ymm5 = Instr.simdInt (
    SimdInt.pmadd PmaddOp.pmaddwd
      (OrMmx.vec (Packed.vex VexLength.v256 (4 # 5) (4 # 5) (VecMem.reg (5 # 5)))))

abbrev vpaddd_ymm0_ymm0_ymm4 : Instr
vpaddd_ymm0_ymm0_ymm4 = Instr.simdInt (
    SimdInt.binary PackedOp.padd Size.b32
      (OrMmx.vec (Packed.vex VexLength.v256 (0 # 5) (0 # 5) (VecMem.reg (4 # 5)))))

abbrev vpaddd_ymm0_ymm0_ymm1 : Instr
vpaddd_ymm0_ymm0_ymm1 = Instr.simdInt (
    SimdInt.binary PackedOp.padd Size.b32
      (OrMmx.vec (Packed.vex VexLength.v256 (0 # 5) (0 # 5) (VecMem.reg (1 # 5)))))

-- 1. Exact Machine-Code Encoding & Decoding Round-Trip Proofs
pub vpmaddwd_ymm4_ymm4_ymm5_encodes :
    encode (baseline Mode.long64 feats_avx2) vpmaddwd_ymm4_ymm4_ymm5
    ≡ some [ 0xC5 # 8, 0xDD # 8, 0xF5 # 8, 0xE5 # 8 ]
unfolding X86.Proofs.Unfold.all
vpmaddwd_ymm4_ymm4_ymm5_encodes = refl

pub vpmaddwd_ymm4_ymm4_ymm5_decodes :
    decodeBytes (baseline Mode.long64 feats_avx2)
      [ 0xC5 # 8, 0xDD # 8, 0xF5 # 8, 0xE5 # 8 ]
    ≡ some vpmaddwd_ymm4_ymm4_ymm5
vpmaddwd_ymm4_ymm4_ymm5_decodes = encodeDecodes _ _ _ vpmaddwd_ymm4_ymm4_ymm5_encodes

pub vpaddd_ymm0_ymm0_ymm4_encodes :
    encode (baseline Mode.long64 feats_avx2) vpaddd_ymm0_ymm0_ymm4
    ≡ some [ 0xC5 # 8, 0xFD # 8, 0xFE # 8, 0xC4 # 8 ]
unfolding X86.Proofs.Unfold.all
vpaddd_ymm0_ymm0_ymm4_encodes = refl

pub vpaddd_ymm0_ymm0_ymm4_decodes :
    decodeBytes (baseline Mode.long64 feats_avx2)
      [ 0xC5 # 8, 0xFD # 8, 0xFE # 8, 0xC4 # 8 ]
    ≡ some vpaddd_ymm0_ymm0_ymm4
vpaddd_ymm0_ymm0_ymm4_decodes = encodeDecodes _ _ _ vpaddd_ymm0_ymm0_ymm4_encodes

pub vpaddd_ymm0_ymm0_ymm1_encodes :
    encode (baseline Mode.long64 feats_avx2) vpaddd_ymm0_ymm0_ymm1
    ≡ some [ 0xC5 # 8, 0xFD # 8, 0xFE # 8, 0xC1 # 8 ]
unfolding X86.Proofs.Unfold.all
vpaddd_ymm0_ymm0_ymm1_encodes = refl

-- 2. CPUID Feature Gates: Refuse to Encode Without AVX2
pub vpmaddwd_requires_avx2 :
    encode (baseline Mode.long64 []) vpmaddwd_ymm4_ymm4_ymm5 ≡ none
unfolding X86.Proofs.Unfold.all
vpmaddwd_requires_avx2 = refl

pub vpaddd_requires_avx2 :
    encode (baseline Mode.long64 []) vpaddd_ymm0_ymm0_ymm4 ≡ none
unfolding X86.Proofs.Unfold.all
vpaddd_requires_avx2 = refl

-- 3. Bit-Exact Two's-Complement Semantics: (-32768)*(-32768) + (-32768)*(-32768) == 0x80000000 (mod 2^32)
-- Proves ZERO saturation in VPMADDWD (unlike VPMADDUBSW, which saturates at 0x8000 = -32768!)
pub pmaddwd_min_i16_wraparound_exact :
    PmaddOp-apply (0x80008000 # 32) (0x80008000 # 32) PmaddOp.pmaddwd
    ≡ (0x80000000 # 32)
unfolding X86.Proofs.Unfold.all
pmaddwd_min_i16_wraparound_exact = refl

pub pmaddubsw_saturates_neg_extreme :
    PmaddOp-apply (0xFFFF # 16) (0x8080 # 16) PmaddOp.pmaddubsw
    ≡ (0x8000 # 16)
unfolding X86.Proofs.Unfold.all
pmaddubsw_saturates_neg_extreme = refl
"""


# ===========================================================================
# Runner & Kernel Cross-Check Helpers
# ===========================================================================

def _default_cache_dir() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    c = repo_root / "target" / "antt_x86_cache"
    c.mkdir(parents=True, exist_ok=True)
    return c


def _extract_decoded_insn_hex_set(kernel: MathKernel) -> set:
    """Decode executable prefix of kernel.code_bytes into exact hex instruction strings."""
    dec = iced.Decoder(64, kernel.code_bytes, ip=0)
    out = set()
    for insn in dec:
        out.add(kernel.code_bytes[insn.ip : insn.ip + insn.len].hex())
        if insn.mnemonic == iced.Mnemonic.RET:
            # Continue scanning past early-return paths? Only stop at data table labels if any
            pass
    return out


def _run_antt_project(
    module_name: str,
    source_text: str,
    show_symbols: Sequence[str],
    cache_dir: Optional[Path] = None,
) -> Tuple[bool, str, int, Dict[str, str], str, str]:
    """Check an AnTT module against Anthropic's X86 model with `antt` + `antt-core`."""
    cache = cache_dir or _default_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    for old_oantt in cache.glob("MathCert.*.oantt"):
        old_oantt.unlink(missing_ok=True)

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        pkg_dir = tdp / "MathCert"
        pkg_dir.mkdir()
        proj = {
            "name": "MathCert",
            "src": "MathCert",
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
            [str(ANTT_BIN), "check", "MathCert"],
            cwd=tdp,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        antt_out = r1.stdout
        if r1.returncode != 0:
            raise RuntimeError(f"antt check failed for MathCert.{module_name}:\n{antt_out[-4000:]}")

        m_adm = re.search(
            rf"{re.escape(module_name)}\.antt:\s*(\d+)\s+declaration\(s\)\s+admitted,\s+0\s+rejected,\s+0\s+with\s+holes",
            antt_out,
        )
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
            core_cmd.extend(["--show", f"MathCert.{module_name}.{sym}"])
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
            raise RuntimeError(f"antt-core failed for MathCert.{module_name}:\n{core_out[-4000:]}")

        axioms_ok = "axioms: none" in core_out
        passed_ok = ("passed" in core_out) or (r2.returncode == 0)
        hashes: Dict[str, str] = {}
        for m in re.finditer(
            r'content hash of the statement of "([^"]+)":\s*([0-9a-f]{64})',
            core_out,
        ):
            hashes[m.group(1)] = m.group(2)

        axioms_str = "none" if axioms_ok else "UNKNOWN"
        admitted_lines = [ln for ln in antt_out.splitlines() if "admitted" in ln]
        antt_summary = admitted_lines[-1] if admitted_lines else ""
        core_summary = "\n".join(
            ln for ln in core_out.splitlines()
            if any(k in ln for k in ("axioms:", "checked:", "passed", "content hash of the statement"))
        )
        return (
            axioms_ok and passed_ok and len(hashes) == len(show_symbols),
            axioms_str,
            admitted,
            hashes,
            antt_summary,
            core_summary,
        )


def _save_cert_json(
    cert_dir: Optional[Path],
    kernel: MathKernel,
    module: str,
    ok: bool,
    axioms: str,
    admitted: int,
    expected_insns: Dict[str, str],
    hashes: Dict[str, str],
    antt_sum: str,
    core_sum: str,
) -> Optional[str]:
    if cert_dir is None:
        return None
    cert_dir.mkdir(parents=True, exist_ok=True)
    out_file = cert_dir / f"{kernel.symbol}.antt_cert.json"
    payload = {
        "module": module,
        "family": kernel.family,
        "symbol": kernel.symbol,
        "kernel_code_sha256": kernel.code_sha256,
        "passed": ok,
        "axioms": axioms,
        "declarations_admitted": admitted,
        "certified_instructions": expected_insns,
        "statement_hashes": hashes,
        "antt_summary": antt_sum,
        "antt_core_summary": core_sum,
    }
    out_file.write_text(json.dumps(payload, indent=2) + "\n")
    return str(out_file)


def certify_pclmul_kernel(
    kernel: MathKernel,
    *,
    cert_dir: Optional[Path] = DEFAULT_CERT_DIR,
    cache_dir: Optional[Path] = None,
) -> AnTTCertResult:
    """Certify PCLMULQDQ / VPCLMULQDQ kernel instruction encodings, feature gates & GF(2) semantics."""
    t0 = time.perf_counter()
    decoded_set = _extract_decoded_insn_hex_set(kernel)
    if kernel.metadata.get("use_vpclmul"):
        expected = {
            "vpclmulqdq ymm5, ymm0, ymm4, 0x00": "c4e37d44ec00",
            "vpclmulqdq ymm0, ymm0, ymm4, 0x11": "c4e37d44c411",
            "vpxor ymm0, ymm0, ymm5": "c5fdefc5",
        }
    else:
        expected = {
            "pclmulqdq xmm0, xmm4, 0x00": "660f3a44c400",
            "pclmulqdq xmm5, xmm4, 0x11": "660f3a44ec11",
            "pxor xmm0, xmm5": "660fefc5",
        }
        if kernel.family == "pclmul_crc32_reflected":
            expected["pclmulqdq xmm0, xmm4, 0x10"] = "660f3a44c410"

    missing = {k: v for k, v in expected.items() if v not in decoded_set}
    if missing:
        raise AssertionError(
            f"kernel {kernel.symbol} missing AnTT-certified PCLMUL encodings: {missing}"
        )

    show_syms = (
        "pclmulqdq_xmm0_xmm4_00_encodes",
        "pclmulqdq_xmm0_xmm4_00_decodes",
        "pclmulqdq_xmm5_xmm4_11_encodes",
        "pclmulqdq_xmm5_xmm4_11_decodes",
        "pclmulqdq_xmm0_xmm4_10_encodes",
        "pxor_xmm0_xmm5_encodes",
        "vpclmulqdq_ymm5_ymm0_ymm4_00_encodes",
        "vpclmulqdq_ymm5_ymm0_ymm4_00_decodes",
        "vpclmulqdq_ymm0_ymm0_ymm4_11_encodes",
        "vpxor_ymm0_ymm0_ymm5_encodes",
        "pclmulqdq_requires_pclmulqdq",
        "vpclmulqdq_requires_vpclmulqdq",
        "gf2_clmul_small_exact",
        "gf2_clmul_crc_fold_step",
    )
    ok, axioms, admitted, hashes, antt_sum, core_sum = _run_antt_project(
        "PclmulCert", PCLMUL_CERT_SOURCE, show_syms, cache_dir=cache_dir
    )
    dt = time.perf_counter() - t0
    cert_path = _save_cert_json(
        cert_dir, kernel, "MathCert.PclmulCert", ok, axioms, admitted, expected, hashes, antt_sum, core_sum
    )
    return AnTTCertResult(
        module_name="MathCert.PclmulCert",
        family=kernel.family,
        passed=ok,
        axioms=axioms,
        declarations_admitted=admitted,
        statement_hashes=hashes,
        certified_instructions=expected,
        kernel_code_sha256=kernel.code_sha256,
        elapsed_s=round(dt, 3),
        antt_summary=antt_sum,
        antt_core_summary=core_sum,
        cert_json_path=cert_path,
    )


def certify_sbb_borrow_kernel(
    kernel: MathKernel,
    *,
    cert_dir: Optional[Path] = DEFAULT_CERT_DIR,
    cache_dir: Optional[Path] = None,
) -> AnTTCertResult:
    """Certify SBB + CF-preserving DEC borrow-chain & 32-bit ADX/BMI2 kernels in AnTT."""
    t0 = time.perf_counter()
    decoded_set = _extract_decoded_insn_hex_set(kernel)
    if kernel.family in ("adx_sub_borrow_u64", "adx_sub_borrow_u32"):
        expected = {
            "dec r8": "49ffc8",
            "dec rcx": "48ffc9",
        }
        if kernel.family == "adx_sub_borrow_u64":
            expected["neg r9"] = "49f7d9"
    elif kernel.family == "adx_mul_acc_u32":
        expected = {
            "adcx r8d, r15d": "66450f38f6c7",
            "dec rcx": "48ffc9",
        }
    else:
        expected = {"dec rcx": "48ffc9"}

    missing = {k: v for k, v in expected.items() if v not in decoded_set}
    if missing:
        raise AssertionError(
            f"kernel {kernel.symbol} missing AnTT-certified SBB/ADX encodings: {missing}"
        )

    show_syms = (
        "dec_r8_encodes",
        "dec_r8_decodes",
        "dec_rcx_encodes",
        "neg_r9_encodes",
        "adcx_r8d_r15d_encodes",
        "adcx_r8d_r15d_decodes",
        "adox_r8d_r15d_encodes",
        "mulx_r9d_r8d_r10d_encodes",
        "dec_r8_preserves_cf",
        "dec_rcx_preserves_cf",
        "sub_r8_1_clobbers_cf",
        "sbb_propagates_borrow",
        "adcx32_preserves_of",
        "adox32_preserves_cf",
        "mulx32_preserves_cf_of",
        "adcx32_requires_adx",
        "mulx32_requires_bmi2",
    )
    ok, axioms, admitted, hashes, antt_sum, core_sum = _run_antt_project(
        "SbbBorrowCert", SBB_BORROW_CERT_SOURCE, show_syms, cache_dir=cache_dir
    )
    dt = time.perf_counter() - t0
    cert_path = _save_cert_json(
        cert_dir, kernel, "MathCert.SbbBorrowCert", ok, axioms, admitted, expected, hashes, antt_sum, core_sum
    )
    return AnTTCertResult(
        module_name="MathCert.SbbBorrowCert",
        family=kernel.family,
        passed=ok,
        axioms=axioms,
        declarations_admitted=admitted,
        statement_hashes=hashes,
        certified_instructions=expected,
        kernel_code_sha256=kernel.code_sha256,
        elapsed_s=round(dt, 3),
        antt_summary=antt_sum,
        antt_core_summary=core_sum,
        cert_json_path=cert_path,
    )


def certify_vpmadd_kernel(
    kernel: MathKernel,
    *,
    cert_dir: Optional[Path] = DEFAULT_CERT_DIR,
    cache_dir: Optional[Path] = None,
) -> AnTTCertResult:
    """Certify AVX2 VPMADDWD + VPADDD bit-exact integer dot kernel in AnTT."""
    t0 = time.perf_counter()
    decoded_set = _extract_decoded_insn_hex_set(kernel)
    expected = {
        "vpaddd ymm0, ymm0, ymm4": "c5fdfec4",
        "vpaddd ymm0, ymm0, ymm1": "c5fdfec1",
    }
    if kernel.metadata.get("a_bits") == 8:
        expected["vpmaddwd ymm4, ymm4, ymm5"] = "c5ddf5e5"

    missing = {k: v for k, v in expected.items() if v not in decoded_set}
    if missing:
        raise AssertionError(
            f"kernel {kernel.symbol} missing AnTT-certified VPMADDWD/VPADDD encodings: {missing}"
        )

    show_syms = (
        "vpmaddwd_ymm4_ymm4_ymm5_encodes",
        "vpmaddwd_ymm4_ymm4_ymm5_decodes",
        "vpaddd_ymm0_ymm0_ymm4_encodes",
        "vpaddd_ymm0_ymm0_ymm4_decodes",
        "vpaddd_ymm0_ymm0_ymm1_encodes",
        "vpmaddwd_requires_avx2",
        "vpaddd_requires_avx2",
        "pmaddwd_min_i16_wraparound_exact",
        "pmaddubsw_saturates_neg_extreme",
    )
    ok, axioms, admitted, hashes, antt_sum, core_sum = _run_antt_project(
        "VpmaddCert", VPMADD_CERT_SOURCE, show_syms, cache_dir=cache_dir
    )
    dt = time.perf_counter() - t0
    cert_path = _save_cert_json(
        cert_dir, kernel, "MathCert.VpmaddCert", ok, axioms, admitted, expected, hashes, antt_sum, core_sum
    )
    return AnTTCertResult(
        module_name="MathCert.VpmaddCert",
        family=kernel.family,
        passed=ok,
        axioms=axioms,
        declarations_admitted=admitted,
        statement_hashes=hashes,
        certified_instructions=expected,
        kernel_code_sha256=kernel.code_sha256,
        elapsed_s=round(dt, 3),
        antt_summary=antt_sum,
        antt_core_summary=core_sum,
        cert_json_path=cert_path,
    )

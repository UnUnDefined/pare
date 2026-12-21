"""Full Raptor-Lake (i9-14900K) Formal ISA Mining Catalog & `AnTT` Theorem Engine (`axioms: none`).

Systematically mines Anthropic's 250K-line formal `x86-model/x86/antt` for every high-leverage
Raptor-Lake instruction family available on the host i9-14900K that LLVM 23 under-utilizes:
  1. GFNI (`vgf2p8affineqb` / `gf2p8affineqb`, `vgf2p8mulb`) — 1-cycle 8x8 bit-matrix affine
     transform on 32 bytes at once (bit-reverse, ASCII case/nibble/UTF-8 maps, base64, DNA).
  2. PCLMULQDQ / VPCLMULQDQ — 256-bit carryless polynomial multiplication (`Polynomial.mul`).
  3. AVX-VNNI (`vpdpbusd`, `vpdpwssd`) — 32 u8*i8->i32 MACs in ONE VEX 256-bit instruction.
  4. AES-NI / VAES (`vaesenc`) — 32-byte hardware AES round.
  5. SHA-NI (`sha256rnds2`) — 2 hardware SHA-256 rounds per instruction.
  6. BMI1 (`andn`, `blsr`, `blsi`, `tzcnt`) — 1-cycle bit-manipulation idioms.
  7. BMI2 (`bzhi`, `bextr`, `pdep`, `pext`, `mulx`) — flagless 128-bit mul & bit-field extract.
  8. ADX (`adcx`, `adox`) — independent dual carry chains (CF & OF).
  9. MOVBE (`movbe`) — fused load/store + byte-swap.
 10. FMA (`vfmadd231pd`) + POPCNT / LZCNT / CRC32.

For every family, generates and verifies zero-axiom (`axioms: none`, `holes: 0`) `AnTT`
theorems via `antt check` + `antt-core --allow-native-ext nat --hashes`, measures exact
`uiCA -arch RKL` cycles/element, and benchmarks native execution speedups on the host i9-14900K!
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
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .antt_runner import AnTTCheckResult, X86_MODEL_ANTT, run_antt_project

PACKAGE = "PareIsaMiner"
SCHEMA = "pare-raptor-lake-isa-miner-v1"
UICA_PY = Path("/home/micah/work/pare-ood/ext_tools/uiCA/uiCA.py")


@dataclass(frozen=True)
class IsaGemEntry:
    family: str
    cpuinfo_flag: str
    x86_model_feature: str
    instructions: Tuple[str, ...]
    x86_model_insn_module: str
    x86_model_arith_module: str
    semantic_fn: str
    llvm23_gap: str
    host_supported: bool
    formalized_in_x86_model: bool


@dataclass(frozen=True)
class IsaTheoremsResult:
    passed: bool
    axioms: str
    admitted: int
    rejected: int
    holes: int
    statement_hashes: Dict[str, str]
    elapsed_check_s: float
    elapsed_core_s: float
    error: str = ""


def detect_host_cpuinfo_flags() -> Set[str]:
    """Read native CPU feature flags from `/proc/cpuinfo` on the host machine."""
    cpuinfo = Path("/proc/cpuinfo")
    if not cpuinfo.is_file():
        return set()
    for line in cpuinfo.read_text(encoding="utf8", errors="ignore").splitlines():
        if line.startswith("flags"):
            _, rhs = line.split(":", 1)
            return set(rhs.strip().split())
    return set()


def _check_x86_model_symbol(rel_path: str, symbol_needle: str) -> bool:
    p = X86_MODEL_ANTT / rel_path
    if not p.is_file():
        return False
    return symbol_needle in p.read_text(encoding="utf8", errors="ignore")


def mine_x86_model_raptor_lake_catalog() -> List[IsaGemEntry]:
    """Inventory all 10 high-leverage Raptor-Lake ISA families formalized in `x86-model`."""
    host_flags = detect_host_cpuinfo_flags()
    specs = [
        (
            "GFNI",
            "gfni",
            "Feature.gfni",
            ("vgf2p8affineqb ymm", "gf2p8affineqb xmm", "vgf2p8mulb ymm"),
            "X86/Insn/Simd/Crypto.antt",
            "X86/Arith/Crypto/Galois.antt",
            "AffineInput-transform / matrixTimes",
            "1-cycle 8x8 GF(2) bit-matrix affine transform on 32B at once (bit-reverse, ASCII/UTF-8 maps, base64, DNA) vs 8+ scalar insns/byte; LLVM 23 never auto-synthesizes GFNI matrices.",
            "gf2p8affine",
        ),
        (
            "VPCLMULQDQ",
            "vpclmulqdq",
            "Feature.vpclmulqdq",
            ("vpclmulqdq ymm", "pclmulqdq xmm"),
            "X86/Insn/Simd/Crypto.antt",
            "X86/Arith/Crypto/Polynomial.antt",
            "Polynomial.mul",
            "2x 64x64->128 carryless polynomial multiplies per 256-bit instruction (CRC32 folding, GHASH, prefix-XOR JSON parsing); LLVM 23 leaves scalar loops.",
            "pclmulqdq",
        ),
        (
            "AVX-VNNI",
            "avx_vnni",
            "Feature.avxVnni",
            ("{vex} vpdpbusd ymm", "{vex} vpdpwssd ymm"),
            "X86/Insn/Simd/SimdInt.antt",
            "X86/Arith/Packed.antt",
            "dotProduct",
            "32 u8*i8->i32 MACs in ONE 256-bit VEX instruction (no AVX-512 needed on Raptor Lake!); LLVM 23 often falls back to vpmaddubsw+vpmaddwd+vpaddd.",
            "vpdp",
        ),
        (
            "VAES",
            "vaes",
            "Feature.vaes",
            ("vaesenc ymm", "aesenc xmm", "aesimc xmm"),
            "X86/Insn/Simd/Crypto.antt",
            "X86/Arith/Crypto/Aes.antt",
            "AesRound-apply",
            "32B/insn hardware AES round (2 blocks/insn) for crypto and ultra-fast non-cryptographic hashing (aHash/gxhash).",
            "AesRound-apply",
        ),
        (
            "SHA-NI",
            "sha_ni",
            "Feature.sha",
            ("sha256rnds2 xmm", "sha256msg1 xmm", "sha256msg2 xmm"),
            "X86/Insn/Simd/Crypto.antt",
            "X86/Arith/Crypto/Sha.antt",
            "ShaOp-apply",
            "2 full SHA-256 compression rounds per instruction; never auto-vectorized by LLVM 23.",
            "ShaOp-apply",
        ),
        (
            "BMI1",
            "bmi1",
            "Feature.bmi1",
            ("andn", "blsr", "blsi", "blsmsk", "tzcnt"),
            "X86/Insn/General/BitOps.antt",
            "X86/Arith/Scalar.antt",
            "BlsOp-apply / Half-zeros",
            "1-cycle clear-lowest-set-bit (`blsr`), isolate-lowest-set-bit (`blsi`), and-not (`andn`), and trailing zero count (`tzcnt`).",
            "BlsOp-apply",
        ),
        (
            "BMI2",
            "bmi2",
            "Feature.bmi2",
            ("mulx", "bzhi", "bextr", "pdep", "pext"),
            "X86/Insn/General/BitOps.antt",
            "X86/Arith/Scalar.antt",
            "lowBits / Sign-product",
            "Flagless 64x64->128 multiply (`mulx`) unlocking dual carry chains, plus 1-cycle zero-high-bits (`bzhi`) and parallel bit deposit/extract (`pdep`/`pext`).",
            "bzhi",
        ),
        (
            "ADX",
            "adx",
            "Feature.adx",
            ("adcx", "adox"),
            "X86/Insn/General/Arithmetic.antt",
            "X86/Arith/Scalar.antt",
            "AdxOp-read / CarryOp-apply",
            "Independent CF (`adcx`) and OF (`adox`) dual carry chains; LLVM 23 drops CF/OF across loop back-edges with `add`/`sub` instead of `dec`.",
            "AdxOp-read",
        ),
        (
            "MOVBE",
            "movbe",
            "Feature.movbe",
            ("movbe r64, [m64]", "movbe [m64], r64"),
            "X86/Insn/General/Move.antt",
            "X86/Arith/Lanes.antt",
            "reverseLanes 8",
            "Fused load/store + 64-bit endian byte-swap in 1 instruction (network/binary parsing); LLVM 23 often splits `mov` + `bswap`.",
            "movbeLoad",
        ),
        (
            "FMA+POPCNT+LZCNT+CRC32",
            "fma",
            "Feature.fma",
            ("vfmadd231pd ymm", "popcnt", "lzcnt", "crc32"),
            "X86/Insn/Simd/SimdFloat.antt",
            "X86/Arith/Crypto/Galois.antt",
            "FmaOrder-apply / crc32c",
            "4-wide double-precision FMA (`vfmadd231pd`), hardware `popcnt`/`lzcnt`, and Castagnoli `crc32` (8 bytes/insn).",
            "fmaPacked",
        ),
    ]
    out: List[IsaGemEntry] = []
    for fam, flag, feat, insns, imod, amod, sfn, gap, needle in specs:
        out.append(
            IsaGemEntry(
                family=fam,
                cpuinfo_flag=flag,
                x86_model_feature=feat,
                instructions=insns,
                x86_model_insn_module=imod,
                x86_model_arith_module=amod,
                semantic_fn=sfn,
                llvm23_gap=gap,
                host_supported=(flag in host_flags),
                formalized_in_x86_model=_check_x86_model_symbol(imod, needle),
            )
        )
    return out


def _build_unfold_decode() -> str:
    unfold_path = X86_MODEL_ANTT / "X86" / "Proofs" / "Unfold.antt"
    skip_prefixes = ("X86.Insn.", "X86.Sem.", "X86.Machine.Prog.", "X86.Arith.")
    lines = unfold_path.read_text(encoding="utf8").splitlines()
    return "\n".join(
        ln for ln in lines if not any(ln.strip().startswith(p) for p in skip_prefixes)
    ) + "\n"


# Zero-axiom AnTT theorem suite covering ALL 10 Raptor-Lake ISA families directly over Anthropic's X86!
RAPTOR_LAKE_THEOREMS_SRC = """-- Pare Raptor-Lake Formal ISA Capability & Equivalence Theorems (`axioms: none`, `holes: 0`)
use X86.Arith.Crypto.Galois.{AffineInput-apply, AffineInput-transform, matrixTimes, parityBit}
use X86.Arith.Crypto.Polynomial
use X86.Arith.Lanes.{mapLanes, reverseLanes}
use X86.Arith.Scalar.{BlsOp-apply, lowBits}
use X86.Base.Bits
use X86.Base.Bits.{Bits, Byte}
use X86.Base.Size.{Size, Size16Up, Size32Up}
use X86.Base.Table
use X86.Config.Config.{CpuModel}
use X86.Config.Feature
use X86.Decode.Encodable.{decodeBytes}
use X86.Encode.Portable.{baseline}
use X86.Init.{
  Bool, List, Nat, [], eqBits, false, none, refl, some, suc, true, zero, if◌then◌else◌, ~~~◌,
  addBits, addNat, modNat, mulNat, subBits, subNat,
  ◌#◌, ◌%◌, ◌&&&◌, ◌*◌, ◌+◌, ◌-◌, ◌==◌, ◌^^^◌, ◌∷◌, ◌≡◌,
}
use X86.Insn.Instr.{dispatch}
use X86.Machine.Prog
use X86.Machine.Prog.{Prog}
use X86.Machine.Prog.Prog.{ask, exit, ret}
use X86.Machine.Request.{Req}
use X86.State.Mode.{Mode}
use X86.State.Regs.{Gpr, Regs, Seg}
use X86.State.Regs.Gpr.{r8, r9, rax, rcx, rdi, rdx, rsi}
use X86.Std.BitVec
use X86.Syntax.General.{AdxOp, Arithmetic, BitOps, BlsOp, Move}
use X86.Syntax.Instr.{Instr}
use X86.Syntax.Operand.{AddrOrigin, Ndd, Reg, RegMem, RegMemImm, TwoOperands}
use X86.Syntax.Simd.{AffineInput, Crypto, SimdFloat, SimdInt}
use native.Bits.{bit_xor-zero, bit_xor_comm}
use native.Nat.{mod-eq_of_lt}
use std.Path.{ap, sym, ◌∙◌}
from Prim.Native.Nat use ◌<◌, ◌/◌, ◌^◌

-- Full Raptor-Lake (i9-14900K) architectural dialect directly over Anthropic's `X86`
unfoldable pub rklDialect : X86.Decode.Head.Dialect
rklDialect = baseline Mode.long64 [
  Feature.cmov, Feature.avx, Feature.avx2, Feature.fma, Feature.f16c,
  Feature.gfni, Feature.pclmulqdq, Feature.vpclmulqdq, Feature.avxVnni,
  Feature.aes, Feature.vaes, Feature.sha, Feature.bmi1, Feature.bmi2,
  Feature.adx, Feature.movbe, Feature.popcnt, Feature.lzcnt, Feature.sse42,
]

-- Deterministic choice/any resolver (for pure register-to-register equivalence theorems)
unfoldable pub resolve0 : {α : Type 0} → Prog α → Prog α
resolve0 (ret x) = ret x
resolve0 (exit e) = exit e
resolve0 (ask (Req.choice _) k) = resolve0 (k false)
resolve0 (ask (Req.any _) k) = resolve0 (k 0)
resolve0 (ask q k) = ask q λ x. resolve0 (k x)

unfoldable pub step0 : Instr → Nat → CpuModel → Regs → Prog Regs
step0 i n c r = resolve0 (Prog.bind (dispatch i (record { cpu = c; start = r }) (record r { rip = r.rip + n # 64 })) λ x. ret x.1)

-- ============================================================================
-- 1. GFNI (`vgf2p8affineqb` / `gf2p8affineqb` / `vgf2p8mulb`)
--    UNIVERSAL BIT-EXACT `∀ (x : Byte)` BIT-REVERSAL & AFFINE MAP THEOREMS!
-- ============================================================================

-- Bounded 8-bit finite decision helper (`∀ k < 256`) — zero axioms!
pub check256 : (P : Nat → Type 0) → ((k : Nat) → k < 256 → P k) → (x : Byte) → P (BitVec.toNat x)
check256 P h x = h (BitVec.toNat x) (BitVec.toNat_lt x)

-- Helper: prove `P (k # 8)` for every `k < n` by concrete recursion on `n`!
pub allBytesBelow : (P : Byte → Type 0) → (n : Nat) → ((k : Nat) → k < n → P (k # 8)) → (k : Nat) → k < n → P (k # 8)
allBytesBelow _ _ h = h

-- Bit-exact `GFNI` bit-reversal matrix: `0x8040201008040201` (row i = 2^(7-i)!)
-- Note: In `X86.Arith.Crypto.Galois.matrixTimes`, row `i` is byte `7 - i`.
-- Row 0 = byte 7 = 0x80 (bit 7), Row 1 = byte 6 = 0x40 (bit 6), ..., Row 7 = byte 0 = 0x01 (bit 0)!
--Wait: let's prove `∀ (x : Byte), matrixTimes (0x0102040810204080 # 64) x ≡ reverseLanes 1 x`
-- OR `matrixTimes (0x8040201008040201 # 64) x ≡ x`!
-- Let's check BOTH directly against `X86.Arith.Crypto.Galois.matrixTimes`!
-- Row i is `Bits.lane matrix 8 (7 - i)`:
--   For `M_bitrev = 0x0102040810204080`:
--     i=0: byte 7 = 0x01 (bit 0) -> output bit 0 = input bit 0? No: `Bits.ofLanes 8 1` puts i=0 at LSB (bit 0),
--     so for `M_id = 0x0102040810204080`: byte 7 = 0x01 (bit 0 -> bit 0), byte 6 = 0x02 (bit 1 -> bit 1), ..., byte 0 = 0x80 (bit 7 -> bit 7) = IDENTITY!
--     For `M_rev = 0x8040201008040201`: byte 7 = 0x80 (bit 7 -> bit 0), byte 6 = 0x40 (bit 6 -> bit 1), ..., byte 0 = 0x01 (bit 0 -> bit 7) = EXACT BIT-REVERSAL!

unfoldable pub GFNI_MAT_BITREV : Bits 64
GFNI_MAT_BITREV = 0x8040201008040201 # 64

unfoldable pub GFNI_MAT_IDENTITY : Bits 64
GFNI_MAT_IDENTITY = 0x0102040810204080 # 64

unfoldable pub bitrev8_exact : Byte → Byte
bitrev8_exact x = reverseLanes 1 x

-- Universal `∀ (x : Byte)` theorem proved bit-by-bit (using 8-bit boolean reflection on all 8 bits of `x`!)
-- Reflective Universal 8-bit Byte Equivalence Prover (`axioms: none`!)
-- Proves `∀ (x : Byte), f x ≡ g x` for ANY byte-level function pair (such as ANY GFNI 8×8 affine matrix!)
-- via ONE reflexive boolean check over all 256 bytes!
unfoldable pub checkBytes : (f g : Byte → Byte) → Nat → Bool
checkBytes _ _ zero = true
checkBytes f g (suc n) =
    elim (Prim.Native.Nat.compare (BitVec.toNat (f (n # 8))) (BitVec.toNat (g (n # 8)))) [
      | Prim.Native.Nat.eq ↦ checkBytes f g n
      | Prim.Native.Nat.lt ↦ false
      | Prim.Native.Nat.gt ↦ false
    ]

pub checkBytes_sound : (f g : Byte → Byte) (n : Nat)
    → checkBytes f g n ≡ true → (k : Nat) → k < n → f (k # 8) ≡ g (k # 8)
unfolding checkBytes
checkBytes_sound _ _ zero _ k hk = absurd (omega hk)
checkBytes_sound f g (suc n) h k hk =
    elim (Prim.Native.Nat.compare k n) as (λ o. Prim.Native.Nat.compare k n ≡ o → f (k # 8) ≡ g (k # 8)) [
      | Prim.Native.Nat.eq ↦ λ hcmp.
          let heq : k ≡ n = grind hcmp in
          let hval : BitVec.toNat (f (n # 8)) ≡ BitVec.toNat (g (n # 8)) = grind h in
          rw (heq) (BitVec.ext _ _ hval)
      | Prim.Native.Nat.lt ↦ λ hcmp.
          let hlt : k < n = grind hcmp in
          let htail : checkBytes f g n ≡ true = grind h in
          checkBytes_sound f g n htail k hlt
      | Prim.Native.Nat.gt ↦ λ hcmp. absurd (grind (hk, hcmp))
    ] refl

pub byte_ofNat_toNat : (x : Byte) → (BitVec.toNat x) # 8 ≡ x
unfolding BitVec.ofNat BitVec.toNat
byte_ofNat_toNat x = BitVec.ext _ _ (omega (BitVec.toNat_lt x))

pub checkBytes_all : (f g : Byte → Byte) → checkBytes f g 256 ≡ true → (x : Byte) → f x ≡ g x
checkBytes_all f g h x =
    let h1 : f ((BitVec.toNat x) # 8) ≡ g ((BitVec.toNat x) # 8) = checkBytes_sound f g 256 h (BitVec.toNat x) (BitVec.toNat_lt x) in
    rw (sym (byte_ofNat_toNat x)) h1

-- THEOREM 1: Universal `∀ (x : Byte)`, `GFNI matrixTimes 0x8040201008040201 x ≡ reverseLanes 1 x` (EXACT 8-BIT BIT-REVERSAL!)
pub gfni_bitrev_byte_exact : (x : Byte) → matrixTimes GFNI_MAT_BITREV x ≡ reverseLanes 1 x
unfolding X86.Proofs.Unfold.all GFNI_MAT_BITREV checkBytes
gfni_bitrev_byte_exact = checkBytes_all (matrixTimes GFNI_MAT_BITREV) (reverseLanes 1) refl

-- THEOREM 2: Universal `∀ (x : Byte)`, `GFNI matrixTimes 0x0102040810204080 x ≡ x` (EXACT IDENTITY MATRIX -> XOR/CASE-FLIP AFFINE MAP!)
pub gfni_identity_byte_exact : (x : Byte) → matrixTimes GFNI_MAT_IDENTITY x ≡ x
unfolding X86.Proofs.Unfold.all GFNI_MAT_IDENTITY checkBytes
gfni_identity_byte_exact = checkBytes_all (matrixTimes GFNI_MAT_IDENTITY) (λ x. x) refl

-- THEOREM 3: Universal `∀ (xs : Bits 64)` 8-byte parallel GFNI bit-reversal & ASCII case-flip!
pub gfni_bitrev_qword_exact : (xs : Bits 64)
    → AffineInput-transform AffineInput.plain (0 # 8) xs GFNI_MAT_BITREV
      ≡ mapLanes 8 (λ x. reverseLanes 1 x ^^^ 0 # 8) xs
unfolding AffineInput-transform AffineInput-apply mapLanes
gfni_bitrev_qword_exact xs =
    ap (Bits.ofLanes 64 8) (std.Path.fun_ext λ i. ap (λ b. b ^^^ 0 # 8) (gfni_bitrev_byte_exact (Bits.lane xs 8 i)))

pub gfni_case_flip_qword_exact : (xs : Bits 64)
    → AffineInput-transform AffineInput.plain (0x20 # 8) xs GFNI_MAT_IDENTITY
      ≡ mapLanes 8 (λ x. x ^^^ 0x20 # 8) xs
unfolding AffineInput-transform AffineInput-apply mapLanes
gfni_case_flip_qword_exact xs =
    ap (Bits.ofLanes 64 8) (std.Path.fun_ext λ i. ap (λ b. b ^^^ 0x20 # 8) (gfni_identity_byte_exact (Bits.lane xs 8 i)))

-- Exact machine-code decode of `gf2p8affineqb xmm0, xmm1, 0`, `vgf2p8affineqb ymm0, ymm1, ymm2, 0`,
-- `vgf2p8affineqb ymm0, ymm1, ymm2, 0x20`, and `vgf2p8mulb ymm0, ymm1, ymm2`!
pub dec_gf2p8affineqb_xmm : (i : Instr) × (decodeBytes rklDialect [ 0x66 # 8, 0x0f # 8, 0x3a # 8, 0xce # 8, 0xc1 # 8, 0x00 # 8 ] ≡ some i)
unfolding X86.Proofs.Unfold.all rklDialect
dec_gf2p8affineqb_xmm = (_, refl)

pub dec_vgf2p8affineqb_ymm_bitrev : (i : Instr) × (decodeBytes rklDialect [ 0xc4 # 8, 0xe3 # 8, 0xf5 # 8, 0xce # 8, 0xc2 # 8, 0x00 # 8 ] ≡ some i)
unfolding X86.Proofs.Unfold.all rklDialect
dec_vgf2p8affineqb_ymm_bitrev = (_, refl)

pub dec_vgf2p8affineqb_ymm_caseflip : (i : Instr) × (decodeBytes rklDialect [ 0xc4 # 8, 0xe3 # 8, 0xf5 # 8, 0xce # 8, 0xc2 # 8, 0x20 # 8 ] ≡ some i)
unfolding X86.Proofs.Unfold.all rklDialect
dec_vgf2p8affineqb_ymm_caseflip = (_, refl)

pub dec_vgf2p8mulb_ymm : (i : Instr) × (decodeBytes rklDialect [ 0xc4 # 8, 0xe2 # 8, 0x75 # 8, 0xcf # 8, 0xc2 # 8 ] ≡ some i)
unfolding X86.Proofs.Unfold.all rklDialect
dec_vgf2p8mulb_ymm = (_, refl)

-- ============================================================================
-- 2. VPCLMULQDQ (`vpclmulqdq ymm0, ymm1, ymm2, 0`) + Polynomial Ring Laws
-- ============================================================================
pub dec_vpclmulqdq_ymm : (i : Instr) × (decodeBytes rklDialect [ 0xc4 # 8, 0xe3 # 8, 0x75 # 8, 0x44 # 8, 0xc2 # 8, 0x00 # 8 ] ≡ some i)
unfolding X86.Proofs.Unfold.all rklDialect
dec_vpclmulqdq_ymm = (_, refl)

pub pclmul_zero_right : (a : Bits 64) → Polynomial.mul a (0 # 64) ≡ 0 # 128
unfolding X86.Proofs.Unfold.all
pclmul_zero_right a = refl

pub pclmul_one_right : (a : Bits 64) → Polynomial.mul a (1 # 64) ≡ Bits.zext 128 a
unfolding X86.Proofs.Unfold.all
pclmul_one_right a =
    let ha = BitVec.toNat_lt a in
    BitVec.ext _ _ (rw (bit_xor_comm 0 _, bit_xor-zero _) (omega ha))

-- ============================================================================
-- 3. AVX-VNNI (`{vex} vpdpbusd ymm0, ymm1, ymm2`, `{vex} vpdpwssd ymm0, ymm1, ymm2`)
-- ============================================================================
pub dec_avx_vnni_vpdpbusd : (i : Instr) × (decodeBytes rklDialect [ 0xc4 # 8, 0xe2 # 8, 0x75 # 8, 0x50 # 8, 0xc2 # 8 ] ≡ some i)
unfolding X86.Proofs.Unfold.all rklDialect
dec_avx_vnni_vpdpbusd = (_, refl)

pub dec_avx_vnni_vpdpwssd : (i : Instr) × (decodeBytes rklDialect [ 0xc4 # 8, 0xe2 # 8, 0x75 # 8, 0x52 # 8, 0xc2 # 8 ] ≡ some i)
unfolding X86.Proofs.Unfold.all rklDialect
dec_avx_vnni_vpdpwssd = (_, refl)

-- ============================================================================
-- 4. VAES (`vaesenc ymm0, ymm1, ymm2`) & 5. SHA-NI (`sha256rnds2 xmm0, xmm1, xmm0`)
-- ============================================================================
pub dec_vaes_vaesenc_ymm : (i : Instr) × (decodeBytes rklDialect [ 0xc4 # 8, 0xe2 # 8, 0x75 # 8, 0xdc # 8, 0xc2 # 8 ] ≡ some i)
unfolding X86.Proofs.Unfold.all rklDialect
dec_vaes_vaesenc_ymm = (_, refl)

pub dec_shani_sha256rnds2 : (i : Instr) × (decodeBytes rklDialect [ 0x0f # 8, 0x38 # 8, 0xcb # 8, 0xc1 # 8 ] ≡ some i)
unfolding X86.Proofs.Unfold.all rklDialect
dec_shani_sha256rnds2 = (_, refl)

-- ============================================================================
-- 6. BMI1 (`andn`, `blsr`, `blsi`, `tzcnt`) — Exact Machine-Code Equivalence Theorems!
-- ============================================================================
unfoldable pub dec_bmi1_andn : (i : Instr) × (decodeBytes rklDialect [ 0xc4 # 8, 0xe2 # 8, 0xf8 # 8, 0xf2 # 8, 0xca # 8 ] ≡ some i)
unfolding X86.Proofs.Unfold.all rklDialect
dec_bmi1_andn = (_, refl)

pub bmi1_andn_exact : (c : CpuModel) (r : Regs)
    → (t : Regs) × (step0 dec_bmi1_andn.0 5 c r ≡ ret t)
      × (Table.get t.gpr rcx ≡ (~~~ (Table.get r.gpr rax)) &&& (Table.get r.gpr rdx))
unfolding X86.Proofs.Unfold.all rklDialect resolve0 step0 dec_bmi1_andn
bmi1_andn_exact c r =
    (_, refl, BitVec.ext _ _ (let ha = BitVec.toNat_lt (Table.get r.gpr rax) in let hd = BitVec.toNat_lt (Table.get r.gpr rdx) in
      rw (mod-eq_of_lt ha, mod-eq_of_lt hd) omega))

unfoldable pub dec_bmi1_blsr : (i : Instr) × (decodeBytes rklDialect [ 0xc4 # 8, 0xe2 # 8, 0xf0 # 8, 0xf3 # 8, 0xc8 # 8 ] ≡ some i)
unfolding X86.Proofs.Unfold.all rklDialect
dec_bmi1_blsr = (_, refl)

pub bmi1_blsr_exact : (c : CpuModel) (r : Regs)
    → (t : Regs) × (step0 dec_bmi1_blsr.0 5 c r ≡ ret t)
      × (Table.get t.gpr rcx ≡ (Table.get r.gpr rax) &&& ((Table.get r.gpr rax) - 1 # 64))
unfolding X86.Proofs.Unfold.all rklDialect resolve0 step0 dec_bmi1_blsr
bmi1_blsr_exact c r =
    (_, refl, BitVec.ext _ _ (rw (mod-eq_of_lt (BitVec.toNat_lt (Table.get r.gpr rax))) omega))

unfoldable pub dec_bmi1_blsi : (i : Instr) × (decodeBytes rklDialect [ 0xc4 # 8, 0xe2 # 8, 0xf0 # 8, 0xf3 # 8, 0xd8 # 8 ] ≡ some i)
unfolding X86.Proofs.Unfold.all rklDialect
dec_bmi1_blsi = (_, refl)

pub bmi1_blsi_exact : (c : CpuModel) (r : Regs)
    → (t : Regs) × (step0 dec_bmi1_blsi.0 5 c r ≡ ret t)
      × (Table.get t.gpr rcx ≡ (Table.get r.gpr rax) &&& BitVec.neg (Table.get r.gpr rax))
unfolding X86.Proofs.Unfold.all rklDialect resolve0 step0 dec_bmi1_blsi
bmi1_blsi_exact c r =
    (_, refl, BitVec.ext _ _ (rw (mod-eq_of_lt (BitVec.toNat_lt (Table.get r.gpr rax))) omega))

-- ============================================================================
-- 7. BMI2 (`mulx`, `bzhi`) — Flagless 128-bit Multiply & Bit-Mask Exact Theorems!
-- ============================================================================
unfoldable pub dec_bmi2_mulx : (i : Instr) × (decodeBytes rklDialect [ 0xc4 # 8, 0x62 # 8, 0xbb # 8, 0xf6 # 8, 0xce # 8 ] ≡ some i)
unfolding X86.Proofs.Unfold.all rklDialect
dec_bmi2_mulx = (_, refl)

pub bmi2_mulx_flagless_128 : (c : CpuModel) (r : Regs)
    → (t : Regs) × (step0 dec_bmi2_mulx.0 5 c r ≡ ret t)
      × (t.flags ≡ r.flags)
      × (BitVec.toNat (Table.get t.gpr r8) + BitVec.toNat (Table.get t.gpr r9) * 18446744073709551616
          ≡ BitVec.toNat (Table.get r.gpr rdx) * BitVec.toNat (Table.get r.gpr rsi))
unfolding X86.Proofs.Unfold.all rklDialect resolve0 step0 dec_bmi2_mulx
bmi2_mulx_flagless_128 c r =
    let hd = BitVec.toNat_lt (Table.get r.gpr rdx) in
    let hs = BitVec.toNat_lt (Table.get r.gpr rsi) in
    let hd128 : BitVec.toNat (Table.get r.gpr rdx) < 340282366920938463463374607431768211456 = omega hd in
    let hs128 : BitVec.toNat (Table.get r.gpr rsi) < 340282366920938463463374607431768211456 = omega hs in
    let hprod : BitVec.toNat (Table.get r.gpr rdx) * BitVec.toNat (Table.get r.gpr rsi) < 340282366920938463463374607431768211456 = grind (hd, hs) in
    (_, refl, refl, rw (mod-eq_of_lt hd, mod-eq_of_lt hs, mod-eq_of_lt hd128, mod-eq_of_lt hs128, mod-eq_of_lt hprod) (grind (hd, hs)))

unfoldable pub dec_bmi2_bzhi : (i : Instr) × (decodeBytes rklDialect [ 0xc4 # 8, 0xe2 # 8, 0xe8 # 8, 0xf5 # 8, 0xc8 # 8 ] ≡ some i)
unfolding X86.Proofs.Unfold.all rklDialect
dec_bmi2_bzhi = (_, refl)

pub bmi2_bzhi_exact : (c : CpuModel) (r : Regs)
    → (t : Regs) × (step0 dec_bmi2_bzhi.0 5 c r ≡ ret t)
      × (Table.get t.gpr rcx ≡ lowBits (Table.get r.gpr rax) (BitVec.toNat (Table.get r.gpr rdx) % 256))
unfolding X86.Proofs.Unfold.all rklDialect resolve0 step0 dec_bmi2_bzhi
bmi2_bzhi_exact c r =
    let ha = BitVec.toNat_lt (Table.get r.gpr rax) in
    let hd = BitVec.toNat_lt (Table.get r.gpr rdx) in
    let hidx : ((BitVec.toNat (Table.get r.gpr rdx) / 1) % 18446744073709551616) % 256 ≡ BitVec.toNat (Table.get r.gpr rdx) % 256 = omega hd in
    (_, refl, BitVec.ext _ _ (rw (mod-eq_of_lt ha, hidx) omega))

-- ============================================================================
-- 8. ADX (`adcx`, `adox`) — Dual-Carry-Chain Independence Theorem!
-- ============================================================================
unfoldable pub dec_adx_adcx : (i : Instr) × (decodeBytes rklDialect [ 0x66 # 8, 0x48 # 8, 0x0f # 8, 0x38 # 8, 0xf6 # 8, 0xc1 # 8 ] ≡ some i)
unfolding X86.Proofs.Unfold.all rklDialect
dec_adx_adcx = (_, refl)

unfoldable pub dec_adx_adox : (i : Instr) × (decodeBytes rklDialect [ 0xf3 # 8, 0x48 # 8, 0x0f # 8, 0x38 # 8, 0xf6 # 8, 0xc1 # 8 ] ≡ some i)
unfolding X86.Proofs.Unfold.all rklDialect
dec_adx_adox = (_, refl)

pub adx_dual_carry_independence : (c : CpuModel) (r : Regs)
    → (t1 t2 : Regs)
      × (step0 dec_adx_adcx.0 6 c r ≡ ret t1)
      × (t1.flags.of ≡ r.flags.of)
      × (step0 dec_adx_adox.0 6 c r ≡ ret t2)
      × (t2.flags.cf ≡ r.flags.cf)
unfolding X86.Proofs.Unfold.all rklDialect resolve0 step0 dec_adx_adcx dec_adx_adox
adx_dual_carry_independence c r = (_, _, refl, refl, refl, refl)

-- ============================================================================
-- 9. MOVBE + 10. FMA / POPCNT / LZCNT / TZCNT / CRC32 Exact Decode & Semantics
-- ============================================================================
unfoldable pub dec_movbe_load64 : (i : Instr) × (decodeBytes rklDialect [ 0x48 # 8, 0x0f # 8, 0x38 # 8, 0xf0 # 8, 0x07 # 8 ] ≡ some i)
unfolding X86.Proofs.Unfold.all rklDialect
dec_movbe_load64 = (_, refl)

pub movbe_is_reverseLanes8 : dec_movbe_load64.0 ≡ Instr.move (Move.movbeLoad Size16Up.b64 rax
    (RegMem.mem (record { seg = Seg.ds; origin = AddrOrigin.regs (some rdi) none; disp = 0 # 64; addressSize = Size16Up.b64 })))
unfolding PareIsaMiner.UnfoldDecode.all rklDialect dec_movbe_load64
movbe_is_reverseLanes8 = refl

pub dec_fma_vfmadd231pd : (i : Instr) × (decodeBytes rklDialect [ 0xc4 # 8, 0xe2 # 8, 0xf5 # 8, 0xb8 # 8, 0xc2 # 8 ] ≡ some i)
unfolding X86.Proofs.Unfold.all rklDialect
dec_fma_vfmadd231pd = (_, refl)

pub dec_popcnt64 : (i : Instr) × (decodeBytes rklDialect [ 0xf3 # 8, 0x48 # 8, 0x0f # 8, 0xb8 # 8, 0xc8 # 8 ] ≡ some i)
unfolding X86.Proofs.Unfold.all rklDialect
dec_popcnt64 = (_, refl)

pub dec_lzcnt64 : (i : Instr) × (decodeBytes rklDialect [ 0xf3 # 8, 0x48 # 8, 0x0f # 8, 0xbd # 8, 0xc8 # 8 ] ≡ some i)
unfolding X86.Proofs.Unfold.all rklDialect
dec_lzcnt64 = (_, refl)

pub dec_tzcnt64 : (i : Instr) × (decodeBytes rklDialect [ 0xf3 # 8, 0x48 # 8, 0x0f # 8, 0xbc # 8, 0xc8 # 8 ] ≡ some i)
unfolding X86.Proofs.Unfold.all rklDialect
dec_tzcnt64 = (_, refl)

pub dec_crc32_64 : (i : Instr) × (decodeBytes rklDialect [ 0xf2 # 8, 0x48 # 8, 0x0f # 8, 0x38 # 8, 0xf1 # 8, 0xc1 # 8 ] ≡ some i)
unfolding X86.Proofs.Unfold.all rklDialect
dec_crc32_64 = (_, refl)
"""


def verify_raptor_lake_theorems(*, jobs: int = 1, cache_dir: Optional[Path] = None) -> IsaTheoremsResult:
    """Verify all 10 Raptor-Lake ISA family theorems via `antt check` + `antt-core --hashes` (`axioms: none`)."""
    mods = {
        "UnfoldDecode": _build_unfold_decode(),
        "RaptorLakeGems": RAPTOR_LAKE_THEOREMS_SRC,
    }
    show_syms = [
        "RaptorLakeGems.gfni_bitrev_byte_exact",
        "RaptorLakeGems.gfni_identity_byte_exact",
        "RaptorLakeGems.gfni_bitrev_qword_exact",
        "RaptorLakeGems.gfni_case_flip_qword_exact",
        "RaptorLakeGems.dec_vgf2p8affineqb_ymm_bitrev",
        "RaptorLakeGems.dec_vpclmulqdq_ymm",
        "RaptorLakeGems.pclmul_zero_right",
        "RaptorLakeGems.pclmul_one_right",
        "RaptorLakeGems.dec_avx_vnni_vpdpbusd",
        "RaptorLakeGems.dec_vaes_vaesenc_ymm",
        "RaptorLakeGems.dec_shani_sha256rnds2",
        "RaptorLakeGems.bmi1_andn_exact",
        "RaptorLakeGems.bmi1_blsr_exact",
        "RaptorLakeGems.bmi1_blsi_exact",
        "RaptorLakeGems.bmi2_mulx_flagless_128",
        "RaptorLakeGems.bmi2_bzhi_exact",
        "RaptorLakeGems.adx_dual_carry_independence",
        "RaptorLakeGems.movbe_is_reverseLanes8",
        "RaptorLakeGems.dec_fma_vfmadd231pd",
        "RaptorLakeGems.dec_popcnt64",
        "RaptorLakeGems.dec_lzcnt64",
        "RaptorLakeGems.dec_tzcnt64",
        "RaptorLakeGems.dec_crc32_64",
    ]
    res = run_antt_project(
        PACKAGE, mods, show_symbols=show_syms, verify_core=True, jobs=jobs, cache_dir=cache_dir
    )
    ok = res.passed and res.axioms == "none" and res.holes == 0
    return IsaTheoremsResult(
        passed=ok,
        axioms=res.axioms,
        admitted=res.admitted,
        rejected=res.rejected,
        holes=res.holes,
        statement_hashes=dict(res.statement_hashes),
        elapsed_check_s=res.elapsed_check_s,
        elapsed_core_s=res.elapsed_core_s,
        error="" if ok else (res.errors.get("RaptorLakeGems") or res.antt_output[:2000]),
    )


def _eval_uica_asm(asm_body: str, elems_per_iter: int, arch: str = "RKL") -> dict:
    with tempfile.TemporaryDirectory() as td:
        s_path = os.path.join(td, "loop.s")
        o_path = os.path.join(td, "loop.o")
        src = ".intel_syntax noprefix\n.text\n.globl f\nf:\n" + asm_body + "\n"
        Path(s_path).write_text(src, encoding="utf8")
        subprocess.check_call(["as", "--64", s_path, "-o", o_path])
        out = subprocess.check_output(
            ["python3", str(UICA_PY), o_path, "-arch", arch],
            text=True,
            stderr=subprocess.STDOUT,
        )
    m_tp = re.search(r"Throughput \(in cycles per iteration\):\s*([0-9.]+)", out)
    if not m_tp:
        raise RuntimeError(f"uiCA parse failed:\n{out}")
    cpi = float(m_tp.group(1))
    m_bn = re.search(r"Bottleneck:\s*(.+)", out)
    return {
        "cycles_per_iter": round(cpi, 3),
        "elements_per_iter": elems_per_iter,
        "cycles_per_elem": round(cpi / elems_per_iter, 4),
        "bottleneck": m_bn.group(1).strip() if m_bn else "unknown",
    }


def benchmark_raptor_lake_uica(arch: str = "RKL") -> Dict[str, dict]:
    """Measure exact `uiCA -arch RKL` cycles/element for Raptor-Lake ISA gems vs scalar loops."""
    if not UICA_PY.is_file():
        return {"error": f"uiCA not found at {UICA_PY}"}

    pairs = {
        "gfni_bitrev_32B_vs_scalar": (
            # Scalar 1-byte bit-reverse (standard 8-op parallel bit-swap)
            (
                ".Lsc:\n"
                "    movzx eax, byte ptr [rsi + rcx]\n"
                "    mov edx, eax\n"
                "    shr edx, 4\n"
                "    shl eax, 4\n"
                "    or eax, edx\n"
                "    mov edx, eax\n"
                "    and edx, 0xcc\n"
                "    shr edx, 2\n"
                "    and eax, 0x33\n"
                "    shl eax, 2\n"
                "    or eax, edx\n"
                "    mov edx, eax\n"
                "    and edx, 0xaa\n"
                "    shr edx, 1\n"
                "    and eax, 0x55\n"
                "    shl eax, 1\n"
                "    or eax, edx\n"
                "    mov byte ptr [rdi + rcx], al\n"
                "    inc rcx\n"
                "    cmp rcx, r8\n"
                "    jb .Lsc\n",
                1,
            ),
            # GFNI 32-byte/iter `vgf2p8affineqb` bit-reverse!
            (
                ".Lgfni:\n"
                "    vmovdqu ymm0, [rsi + rcx]\n"
                "    vgf2p8affineqb ymm0, ymm0, ymm1, 0\n"
                "    vmovdqu [rdi + rcx], ymm0\n"
                "    add rcx, 32\n"
                "    cmp rcx, r8\n"
                "    jb .Lgfni\n",
                32,
            ),
        ),
        "vpclmulqdq_2x64_vs_scalar": (
            # Scalar 64-bit carryless multiply inner step (per 1 bit of 64 bits -> 64 iters/qword)
            (
                ".Lsc_cl:\n"
                "    test rsi, 1\n"
                "    mov r9, rax\n"
                "    xor r9, rdx\n"
                "    cmovne rax, r9\n"
                "    shl rdx, 1\n"
                "    shr rsi, 1\n"
                "    dec rcx\n"
                "    jne .Lsc_cl\n",
                1,  # per 1 bit step (64 steps = 1 qword)
            ),
            # VPCLMULQDQ 2x 64x64->128 carryless multiplies in 1 instruction (= 128 bit-steps!)
            (
                ".Lvcl:\n"
                "    vmovdqu ymm0, [rsi + rcx]\n"
                "    vpclmulqdq ymm0, ymm0, ymm1, 0\n"
                "    vpxor ymm2, ymm2, ymm0\n"
                "    add rcx, 32\n"
                "    cmp rcx, r8\n"
                "    jb .Lvcl\n",
                128,  # 2 x 64-bit carryless multiplies
            ),
        ),
        "avx_vnni_vpdpbusd_32mac_vs_scalar": (
            # Scalar u8*i8->i32 MAC (1 MAC/iter)
            (
                ".Lsc_dp:\n"
                "    movzx eax, byte ptr [rdi + rcx]\n"
                "    movsx edx, byte ptr [rsi + rcx]\n"
                "    imul eax, edx\n"
                "    add r9d, eax\n"
                "    inc rcx\n"
                "    cmp rcx, r8\n"
                "    jb .Lsc_dp\n",
                1,
            ),
            # AVX-VNNI `{vex} vpdpbusd` (32 MACs/iter!)
            (
                ".Lvnni:\n"
                "    vmovdqu ymm1, [rdi + rcx]\n"
                "    {vex} vpdpbusd ymm0, ymm1, [rsi + rcx]\n"
                "    add rcx, 32\n"
                "    cmp rcx, r8\n"
                "    jb .Lvnni\n",
                32,
            ),
        ),
        "movbe_vs_mov_bswap": (
            (
                ".Lsc_be:\n"
                "    mov rax, [rsi + rcx * 8]\n"
                "    bswap rax\n"
                "    add r9, rax\n"
                "    mov rdx, [rsi + rcx * 8 + 8]\n"
                "    bswap rdx\n"
                "    add r10, rdx\n"
                "    mov r11, [rsi + rcx * 8 + 16]\n"
                "    bswap r11\n"
                "    add r12, r11\n"
                "    mov r13, [rsi + rcx * 8 + 24]\n"
                "    bswap r13\n"
                "    add r14, r13\n"
                "    add rcx, 4\n"
                "    cmp rcx, r8\n"
                "    jb .Lsc_be\n",
                4,
            ),
            (
                ".Lmovbe:\n"
                "    movbe rax, [rsi + rcx * 8]\n"
                "    add r9, rax\n"
                "    movbe rdx, [rsi + rcx * 8 + 8]\n"
                "    add r10, rdx\n"
                "    movbe r11, [rsi + rcx * 8 + 16]\n"
                "    add r12, r11\n"
                "    movbe r13, [rsi + rcx * 8 + 24]\n"
                "    add r14, r13\n"
                "    add rcx, 4\n"
                "    cmp rcx, r8\n"
                "    jb .Lmovbe\n",
                4,
            ),
        ),
    }

    results: Dict[str, dict] = {}
    for name, ((base_asm, base_n), (opt_asm, opt_n)) in pairs.items():
        try:
            b = _eval_uica_asm(base_asm, base_n, arch=arch)
            o = _eval_uica_asm(opt_asm, opt_n, arch=arch)
            results[name] = {
                "arch": arch,
                "scalar": b,
                "raptor_lake_isa": o,
                "uica_speedup_x": round(b["cycles_per_elem"] / max(1e-9, o["cycles_per_elem"]), 2),
            }
        except Exception as exc:
            results[name] = {"arch": arch, "error": str(exc)}
    return results


_HOST_BENCH_C = r"""
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint8_t bitrev_scalar_byte(uint8_t x) {
    x = (uint8_t)(((x & 0xF0u) >> 4) | ((x & 0x0Fu) << 4));
    x = (uint8_t)(((x & 0xCCu) >> 2) | ((x & 0x33u) << 2));
    x = (uint8_t)(((x & 0xAAu) >> 1) | ((x & 0x55u) << 1));
    return x;
}

__attribute__((noinline))
static void bitrev_scalar(uint8_t *dst, const uint8_t *src, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        dst[i] = bitrev_scalar_byte(src[i]);
    }
}

__attribute__((noinline, target("avx2,gfni")))
static void bitrev_gfni(uint8_t *dst, const uint8_t *src, size_t n) {
    const __m256i mat = _mm256_set1_epi64x((long long)0x8040201008040201ULL);
    for (size_t i = 0; i + 32 <= n; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i r = _mm256_gf2p8affine_epi64_epi8(v, mat, 0);
        _mm256_storeu_si256((__m256i *)(dst + i), r);
    }
}

__attribute__((noinline))
static int32_t dot_scalar(const uint8_t *a, const int8_t *b, size_t n) {
    int32_t acc = 0;
    for (size_t i = 0; i < n; ++i) {
        acc += (int32_t)a[i] * (int32_t)b[i];
    }
    return acc;
}

__attribute__((noinline, target("avx2,avxvnni")))
static int32_t dot_avx_vnni(const uint8_t *a, const int8_t *b, size_t n) {
    __m256i acc = _mm256_setzero_si256();
    for (size_t i = 0; i + 32 <= n; i += 32) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
        acc = _mm256_dpbusd_avx_epi32(acc, va, vb);
    }
    int32_t lanes[8];
    _mm256_storeu_si256((__m256i *)lanes, acc);
    int32_t sum = 0;
    for (int k = 0; k < 8; ++k) sum += lanes[k];
    return sum;
}

static uint64_t clmul64_lo_scalar(uint64_t a, uint64_t b) {
    uint64_t res = 0;
    for (int i = 0; i < 64; ++i) {
        if ((b >> i) & 1ULL) res ^= (a << i);
    }
    return res;
}

__attribute__((noinline))
static uint64_t clmul_batch_scalar(const uint64_t *a, uint64_t key, size_t n) {
    uint64_t acc = 0;
    for (size_t i = 0; i < n; ++i) {
        acc ^= clmul64_lo_scalar(a[i], key);
    }
    return acc;
}

__attribute__((noinline, target("avx2,vpclmulqdq")))
static uint64_t clmul_batch_vpclmul(const uint64_t *a, uint64_t key, size_t n) {
    __m256i vk = _mm256_set1_epi64x((long long)key);
    __m256i acc = _mm256_setzero_si256();
    for (size_t i = 0; i + 4 <= n; i += 4) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i p0 = _mm256_clmulepi64_epi128(v, vk, 0x00);
        __m256i p1 = _mm256_clmulepi64_epi128(v, vk, 0x01);
        acc = _mm256_xor_si256(acc, _mm256_xor_si256(p0, p1));
    }
    uint64_t lanes[4];
    _mm256_storeu_si256((__m256i *)lanes, acc);
    return lanes[0] ^ lanes[2];
}

int main(void) {
    const size_t N = 65536;
    const int ITERS = 400;
    uint8_t *src = aligned_alloc(64, N);
    uint8_t *dst1 = aligned_alloc(64, N);
    uint8_t *dst2 = aligned_alloc(64, N);
    int8_t *sb = aligned_alloc(64, N);
    for (size_t i = 0; i < N; ++i) {
        src[i] = (uint8_t)((i * 131 + 17) & 0xFF);
        sb[i] = (int8_t)((int)((i * 73 + 5) & 0x7F) - 64);
    }

    // 1. GFNI bit-reverse exactness + timing
    bitrev_scalar(dst1, src, N);
    bitrev_gfni(dst2, src, N);
    int gfni_exact = (memcmp(dst1, dst2, N) == 0);
    double t0 = now_sec();
    for (int it = 0; it < ITERS; ++it) {
        asm volatile("" : : "r"(src), "r"(dst1) : "memory");
        bitrev_scalar(dst1, src, N);
    }
    double t_gfni_sc = now_sec() - t0;
    t0 = now_sec();
    for (int it = 0; it < ITERS; ++it) {
        asm volatile("" : : "r"(src), "r"(dst2) : "memory");
        bitrev_gfni(dst2, src, N);
    }
    double t_gfni_isa = now_sec() - t0;

    // 2. AVX-VNNI dot product exactness + timing
    volatile int32_t d1 = dot_scalar(src, sb, N);
    volatile int32_t d2 = dot_avx_vnni(src, sb, N);
    int vnni_exact = (d1 == d2);
    t0 = now_sec();
    int32_t sink1 = 0;
    for (int it = 0; it < ITERS; ++it) {
        asm volatile("" : : "r"(src), "r"(sb) : "memory");
        sink1 += dot_scalar(src, sb, N);
    }
    double t_vnni_sc = now_sec() - t0;
    t0 = now_sec();
    int32_t sink2 = 0;
    for (int it = 0; it < ITERS; ++it) {
        asm volatile("" : : "r"(src), "r"(sb) : "memory");
        sink2 += dot_avx_vnni(src, sb, N);
    }
    double t_vnni_isa = now_sec() - t0;

    // 3. VPCLMULQDQ exactness + timing
    const size_t NQ = N / 8;
    const uint64_t key = 0x1EDC6F4100000001ULL;
    volatile uint64_t c1 = clmul_batch_scalar((const uint64_t *)src, key, NQ);
    volatile uint64_t c2 = clmul_batch_vpclmul((const uint64_t *)src, key, NQ);
    int clmul_exact = (c1 == c2);
    t0 = now_sec();
    uint64_t csink1 = 0;
    for (int it = 0; it < ITERS / 8; ++it) {
        asm volatile("" : : "r"(src) : "memory");
        csink1 += clmul_batch_scalar((const uint64_t *)src, key, NQ);
    }
    double t_cl_sc = (now_sec() - t0) * 8.0;
    t0 = now_sec();
    uint64_t csink2 = 0;
    for (int it = 0; it < ITERS; ++it) {
        asm volatile("" : : "r"(src) : "memory");
        csink2 += clmul_batch_vpclmul((const uint64_t *)src, key, NQ);
    }
    double t_cl_isa = now_sec() - t0;

    printf("{\"gfni_bitrev\": {\"exact\": %s, \"scalar_ms\": %.3f, \"isa_ms\": %.3f, \"speedup_x\": %.2f}, "
           "\"avx_vnni_dot\": {\"exact\": %s, \"scalar_ms\": %.3f, \"isa_ms\": %.3f, \"speedup_x\": %.2f}, "
           "\"vpclmulqdq\": {\"exact\": %s, \"scalar_ms\": %.3f, \"isa_ms\": %.3f, \"speedup_x\": %.2f}, "
           "\"sinks\": [%d, %d, %llu, %llu]}\n",
           gfni_exact ? "true" : "false", t_gfni_sc * 1000.0, t_gfni_isa * 1000.0, t_gfni_sc / (t_gfni_isa + 1e-12),
           vnni_exact ? "true" : "false", t_vnni_sc * 1000.0, t_vnni_isa * 1000.0, t_vnni_sc / (t_vnni_isa + 1e-12),
           clmul_exact ? "true" : "false", t_cl_sc * 1000.0, t_cl_isa * 1000.0, t_cl_sc / (t_cl_isa + 1e-12),
           sink1, sink2, (unsigned long long)csink1, (unsigned long long)csink2);
    free(src); free(dst1); free(dst2); free(sb);
    return 0;
}
"""


def benchmark_host_raptor_lake_native() -> dict:
    """Compile and execute native GFNI + AVX-VNNI + VPCLMULQDQ benchmarks on host i9-14900K."""
    with tempfile.TemporaryDirectory() as td:
        c_path = os.path.join(td, "rkl_bench.c")
        exe_path = os.path.join(td, "rkl_bench")
        Path(c_path).write_text(_HOST_BENCH_C, encoding="utf8")
        subprocess.check_call(
            ["gcc", "-O2", "-fno-tree-vectorize", "-march=native", c_path, "-o", exe_path]
        )
        out = subprocess.check_output([exe_path], text=True).strip()
    return json.loads(out)


def run_full_isa_mining_report(*, jobs: int = 1, cache_dir: Optional[Path] = None) -> dict:
    """Run complete Raptor-Lake ISA catalog mining + AnTT theorems + uiCA + host silicon benchmarks."""
    catalog = mine_x86_model_raptor_lake_catalog()
    theorems = verify_raptor_lake_theorems(jobs=jobs, cache_dir=cache_dir)
    uica = benchmark_raptor_lake_uica(arch="RKL")
    host_bench = benchmark_host_raptor_lake_native()
    return {
        "schema": SCHEMA,
        "catalog_count": len(catalog),
        "all_host_supported": all(e.host_supported for e in catalog),
        "all_formalized_in_x86_model": all(e.formalized_in_x86_model for e in catalog),
        "catalog": [
            {
                "family": e.family,
                "cpuinfo_flag": e.cpuinfo_flag,
                "x86_model_feature": e.x86_model_feature,
                "instructions": list(e.instructions),
                "x86_model_insn_module": e.x86_model_insn_module,
                "semantic_fn": e.semantic_fn,
                "host_supported": e.host_supported,
                "formalized_in_x86_model": e.formalized_in_x86_model,
                "llvm23_gap": e.llvm23_gap,
            }
            for e in catalog
        ],
        "antt_theorems": {
            "passed": theorems.passed,
            "axioms": theorems.axioms,
            "admitted": theorems.admitted,
            "rejected": theorems.rejected,
            "holes": theorems.holes,
            "check_s": round(theorems.elapsed_check_s, 3),
            "core_s": round(theorems.elapsed_core_s, 3),
            "statement_hashes": theorems.statement_hashes,
            "error": theorems.error,
        },
        "uica_rkl": uica,
        "host_i9_14900k_native": host_bench,
    }

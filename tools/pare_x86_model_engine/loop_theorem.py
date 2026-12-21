"""Complete Arbitrary-Length (`∀ n : Nat`) Inductive Machine-Code Loop Theorem Engine (`axioms: none`).

Directly closes the #1 formal-methods frontier from Iter-13 LoopSynth:
  Proves universally quantified arbitrary-length (`∀ n : Nat`) loop correctness directly
  over Anthropic's `x86-model/x86/antt` (`X86.Decode.decodeBytes` + `X86.Insn.Instr.dispatch`
  + `X86.Base.Address.Contents`), with `axioms: none` and `0` holes verified by
  `antt-core --allow-native-ext nat --hashes`.

Three zero-axiom proof layers per kernel:
  1. Exact decode (`decodeBytes`) for every machine-code instruction in the loop body.
  2. Exact single-iteration inductive preservation (`step_iter`) over `X86.Insn.Instr.dispatch`
     interpreted on flat 64-bit symbolic byte-addressed memory (`runFlat` on `Contents`),
     proving:
       - exact limb-sum + carry-out update (stride 1 or stride 8),
       - exact `dec` CF-preservation (from `X86.Insn.General.Arithmetic.run`),
       - exact `jne` branch/fallthrough control flow (`rip` -> `loop_rip` vs `exit_rip`),
       - preservation of ALL SysV ABI callee-saved GPRs (`rbx, rbp, r12, r13, r14, r15, rsp`),
         all non-GPR state `rest`, and all non-overlapping memory bytes!
  3. Universal arbitrary-length (`∀ n : Nat`) structural induction (`loop_correct_all_n`)
     from `k = 0` to `k = stride * n` for ALL `n : Nat`!

Also includes mutated-loop-body soundness traps (e.g., mutating `dec r9` -> `sub r9, 1`
which clobbers `CF`, or mutating pointer stride `+8` -> `+16`) that MUST fail AnTT.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

from .antt_runner import AnTTCheckResult, X86_MODEL_ANTT, run_antt_project

PACKAGE = "PareLoopEngine"
SCHEMA = "pare-loop-theorem-v1"

SYSV_CALLEE_SAVED = ("rbx", "rbp", "r12", "r13", "r14", "r15", "rsp")


@dataclass(frozen=True)
class LoopCertSpec:
    """Parametric specification of a machine-code carry-chain loop to certify for ∀ n : Nat."""

    name: str
    family: str
    stride: int  # limbs per iteration (1 for .Ltail, 8 for .Lloop)
    body_hex: Tuple[str, ...]
    body_asm: Tuple[str, ...]
    loop_rip: int
    exit_rip: int
    dst_reg: str = "rdi"
    src_reg: str = "rsi"
    cnt_reg: str = "r9"
    tmp_reg: str = "r8"
    features: Tuple[str, ...] = ("adx",)
    callee_saved: Tuple[str, ...] = SYSV_CALLEE_SAVED


@dataclass(frozen=True)
class LoopCertResult:
    name: str
    family: str
    stride: int
    certified: bool
    axioms: str
    holes: int
    admitted: int
    rejected: int
    statement_hashes: Dict[str, str]
    elapsed_check_s: float
    elapsed_core_s: float
    error: str = ""


def _build_unfold_decode() -> str:
    """Unfold table evaluating `decodeBytes` to concrete `Instr` without unfolding `Instr.dispatch`."""
    unfold_path = X86_MODEL_ANTT / "X86" / "Proofs" / "Unfold.antt"
    skip_prefixes = ("X86.Insn.", "X86.Sem.", "X86.Machine.Prog.", "X86.Arith.")
    lines = unfold_path.read_text(encoding="utf8").splitlines()
    return "\n".join(
        ln for ln in lines if not any(ln.strip().startswith(p) for p in skip_prefixes)
    ) + "\n"


def _bytes_antt(hex_s: str) -> Tuple[str, int]:
    bs = bytes.fromhex(hex_s)
    return "[ " + ", ".join(f"{b} # 8" for b in bs) + " ]", len(bs)


LOOP_PRELUDE_SRC = """-- Pare Zero-Axiom Flat-64-Bit Machine-Code Loop Semantics & Induction Prelude (`axioms: none`)
use X86.Arith.Scalar.{
  AdxOp-flag, AdxOp-read, CarryOp-apply, UnaryOp-apply, UnaryOp-flags, addFlags, Cond-holds,
  resultFlags, subFlags,
}
use X86.Base.Address.{
  Contents, Contents-read, Contents-write, Loc, Loc-place, PAddr, Size32Up-wrap, byteAfter,
  canonicalAt,
}
use X86.Base.Bits
use X86.Base.Bits.{Bits, Byte}
use X86.Base.Prelude.{compareNat, ◌≤ᵇ◌}
use X86.Base.Size.{Size, Size16Up, Size32Up, Size32Up-size, bits as Size-bits, bytes as Size-bytes}
use X86.Base.Table
use X86.Config.Config.{CpuModel}
use X86.Init.{
  Bool, List, Nat, Option, [], addBits, addNat, divNat, eqBits, eqNat, false, modNat, mulNat, none,
  refl, some, subBits, subNat, suc, true, zero, !◌, if◌then◌else◌, ◌!=◌, ◌#◌, ◌%◌, ◌&&◌, ◌&&&◌, ◌*◌, ◌+◌, ◌-◌,
  ◌/◌, ◌<<<◌, ◌==◌, ◌>>>◌, ◌|||◌, ◌^◌, ◌∷◌, ◌≡◌, ◌⊎◌,
}
use X86.Insn.Instr.{dispatch}
use X86.Insn.ReadWrite.{effectiveAddress, locateMem, readMem, writeMem}
use X86.Machine.Prog
use X86.Machine.Prog.{Prog}
use X86.Machine.Prog.Prog.{ask, exit, ret}
use X86.Machine.Request.{Req}
use X86.Proofs.Basics.{beq_false_of_ne, beq_self}
use X86.Proofs.Bytes.{Contents-get_write, written_outside}
use X86.Sem.Access.{
  checkAlignment, checkLass, checksAlignment, linearAddress, linearAligned, load, loadAs, locate,
  locatePages, store, storeAs,
}
use X86.Sem.Physical
use X86.Sem.Segmentation
use X86.Sem.Sem.{Env}
use X86.State.Control.{Cr4-linearBits, Flags}
use X86.State.Mode.{Mode, Regs-addressWidth, Regs-ignoresTags, Regs-in64BitMode, Regs-mode}
use X86.State.Regs.{Gpr, Regs, Seg, eqGpr}
use X86.State.Translation.{Access, AccessKind, Translation, eqAccessKind}
use X86.Std.BitVec
use X86.Std.List
use X86.Std.Nat.{beq}
use X86.Syntax.General.{AdxOp, Arithmetic, Branch, FlagEffect, Move, UnaryOp}
use X86.Syntax.Instr.{Instr}
use X86.Syntax.Operand.{AddrOrigin, Address, Cond, Ndd, Reg, RegMem, RegMemImm, RmwDest, TwoOperands}
use native.Bits.{
  digit_laws, eq_of_test_bit-eq, test_bit, test_bit-div-two-pow, test_bit-mod-two-pow,
  test_bit-mul-two-pow,
}
use native.Bool.{ltb}
use native.Nat.{mod-eq_of_lt}
use native.Numerals.{unary_clauses}
use std.Path.{ap, subst, sym, ◌∙◌}
from Prim.Native.Nat use bit_and, bit_or, bit_xor, ◌<◌, ◌≤◌

-- 1. Flat 64-bit symbolic byte-addressed memory execution directly over `X86.Machine.Prog`
pub data FlatOutcome (α : Type 0) : Type 0 where
  ok : α → Contents → FlatOutcome α
  fault : FlatOutcome α

unfoldable pub runFlat : {α : Type 0} (mem : Contents) → Prog α → FlatOutcome α
runFlat mem (ret a) = FlatOutcome.ok a mem
runFlat mem (exit _) = FlatOutcome.fault
runFlat mem (ask (Req.choice _) k) = runFlat mem (k false)
runFlat mem (ask (Req.any _) k) = runFlat mem (k 0)
runFlat mem (ask (Req.translate la _) k) = runFlat mem (k (Translation.ok (Bits.toNat la)))
runFlat mem (ask (Req.load loc) k) = runFlat mem (k (Contents-read mem (8 * List.length loc) loc))
runFlat mem (ask (Req.store _ bytes) k) = runFlat (Contents-write mem bytes) (k tt)
runFlat mem (ask (Req.fence _) k) = runFlat mem (k tt)
runFlat mem (ask _ _) = FlatOutcome.fault

pub runFlat_bind : {α β : Type 0} (mem : Contents) (m : Prog α) (f : α → Prog β)
    → runFlat mem (Prog.bind m f)
      ≡ elim (runFlat mem m) [ | FlatOutcome.ok a mem' ↦ runFlat mem' (f a) | FlatOutcome.fault ↦ FlatOutcome.fault ]
unfolding runFlat Prog.bind
runFlat_bind mem (ret a) f = refl
runFlat_bind mem (exit _) f = refl
runFlat_bind mem (ask (Req.choice _) k) f = runFlat_bind mem (k false) f
runFlat_bind mem (ask (Req.any _) k) f = runFlat_bind mem (k 0) f
runFlat_bind mem (ask (Req.translate la _) k) f = runFlat_bind mem (k (Translation.ok (Bits.toNat la))) f
runFlat_bind mem (ask (Req.load loc) k) f = runFlat_bind mem (k (Contents-read mem (8 * List.length loc) loc)) f
runFlat_bind mem (ask (Req.store _ bytes) k) f = runFlat_bind (Contents-write mem bytes) (k tt) f
runFlat_bind mem (ask (Req.fence _) k) f = runFlat_bind mem (k tt) f
runFlat_bind mem (ask (Req.translatePhysical _ _) _) _ = refl
runFlat_bind mem (ask (Req.fetch _) _) _ = refl
runFlat_bind mem (ask (Req.rmw _ _ _) _) _ = refl
runFlat_bind mem (ask (Req.persist _) _) _ = refl
runFlat_bind mem (ask (Req.changeTlb _) _) _ = refl
runFlat_bind mem (ask Req.readApic _) _ = refl
runFlat_bind mem (ask (Req.writeApic _) _) _ = refl
runFlat_bind mem (ask (Req.platform _) _) _ = refl
runFlat_bind mem (ask (Req.virt _) _) _ = refl

-- 2. Flat 64-bit user-mode architectural predicate (standard SysV Linux x86-64 ABI;
--    does NOT require `cr0.am == false`, so it holds under Linux `CR0.AM = 1` as well!)
abbrev pub Flat64 : (r : Regs) → Type 0
Flat64 r =
    (Regs-mode r ≡ Mode.long64)
    × (r.cr4.la57 ≡ false)
    × (r.cr4.lass ≡ false)
    × (Regs-ignoresTags r ≡ false)

pub set_overwrite : (t : Table.Table Gpr (Bits 64)) (k : Gpr) (v1 v2 : Bits 64)
    → Table.set (Table.set t k v1) k v2 ≡ Table.set t k v2
unfolding Table.set Table.get
set_overwrite t k v1 v2 =
    Table.ext _ _ λ g.
      elim (g == k) as (λ b. (if b then v2 else (if b then v1 else Table.get t g)) ≡ (if b then v2 else Table.get t g)) [
        | true ↦ refl
        | false ↦ refl
      ]

-- Flat64 is preserved by any rip/gpr/flags update
pub Flat64_upd : (r : Regs) (rip' : Bits 64) (gpr' : Table.Table Gpr (Bits 64)) (fl' : Flags)
    → Flat64 r → Flat64 (record r { rip = rip'; gpr = gpr'; flags = fl' })
unfolding Regs-mode Regs-ignoresTags X86.State.Mode.Regs-in64BitMode X86.State.Mode.Regs-inUserMode
Flat64_upd r rip' gpr' fl' h = h

-- Canonical 8-byte aligned user-space qword address (a % 8 = 0, a + 8 < 2^47)
abbrev pub ValidQwordAddr : (a : Nat) → Type 0
ValidQwordAddr a = (a % 8 ≡ 0) × (a + 8 < 140737488355328)

-- Canonical 48-bit user-space code address (rip < 2^47)
abbrev pub ValidCodeAddr : (a : Nat) → Type 0
ValidCodeAddr a = a < 140737488355328

-- Little-endian 64-bit qword read/write on `X86.Base.Address.Contents`
unfoldable pub qwordLoc : PAddr → Loc
qwordLoc a = [ a, a + 1, a + 2, a + 3, a + 4, a + 5, a + 6, a + 7 ]

unfoldable pub read64 : Contents → PAddr → Bits 64
read64 mem a = Contents-read mem 64 (qwordLoc a)

unfoldable pub write64 : Contents → PAddr → Bits 64 → Contents
write64 mem a v = Contents-write mem (Loc-place (qwordLoc a) v)

-- Non-GPR state projection (preserved identically by every loop instruction)
unfoldable pub rest : Regs → Regs
rest r = record r { rip = 0 # 64; gpr = Table.const (0 # 64); flags = record { cf = false; pf = false; af = false; zf = false; sf = false; of = false; df = false } }

-- Single-instruction flat step directly through `X86.Insn.Instr.dispatch`
unfoldable pub stepFlat : Instr → Nat → CpuModel → Contents → Regs → FlatOutcome Regs
stepFlat i n c mem r =
    runFlat mem (Prog.bind (dispatch i (record { cpu = c; start = r }) (record r { rip = r.rip + n # 64 })) λ x. ret x.1)

-- 3. Zero-axiom bit-level qword read/write round-trip & disjointness laws
pub ruleset loop_digit_laws = (digit_laws, test_bit-mod-two-pow, test_bit-mul-two-pow, test_bit-div-two-pow)

pub qwordLoc_range' : (a : PAddr) → List.range' a 8 ≡ qwordLoc a
unfolding qwordLoc
qwordLoc_range' a = simp unary_clauses refl

pub write64_outside : (mem : Contents) (a b : PAddr) (v : Bits 64)
    → ((b < a) ⊎ (a + 8 ≤ b))
    → Table.get (write64 mem a v) b ≡ Table.get mem b
unfolding write64 qwordLoc Loc-place Contents-write byteAfter
write64_outside mem a b v hdisj =
    let h0 : (b == a) ≡ false = grind_qf in
    let h1 : (b == a + 1) ≡ false = grind_qf in
    let h2 : (b == a + 2) ≡ false = grind_qf in
    let h3 : (b == a + 3) ≡ false = grind_qf in
    let h4 : (b == a + 4) ≡ false = grind_qf in
    let h5 : (b == a + 5) ≡ false = grind_qf in
    let h6 : (b == a + 6) ≡ false = grind_qf in
    let h7 : (b == a + 7) ≡ false = grind_qf in
    Contents-get_write mem (Loc-place (qwordLoc a) v) b ∙
      rw (h0, h1, h2, h3, h4, h5, h6, h7) refl

pub write64_get_offset : (mem : Contents) (a : PAddr) (v : Bits 64) (k : Nat) → k < 8
    → Table.get (write64 mem a v) (a + k) ≡ Bits.lane v 8 k
unfolding write64 qwordLoc Loc-place byteAfter
write64_get_offset mem a v zero _ =
    let h : Table.get (write64 mem a v) (a + 0) ≡ byteAfter (a + 0) (Table.get mem (a + 0)) (Loc-place (qwordLoc a) v) =
      Contents-get_write mem (Loc-place (qwordLoc a) v) (a + 0) in
    h ∙ (let h0 : (a + 0 == a) ≡ true = grind_qf in
         let h1 : (a + 0 == a + 1) ≡ false = grind_qf in
         let h2 : (a + 0 == a + 2) ≡ false = grind_qf in
         let h3 : (a + 0 == a + 3) ≡ false = grind_qf in
         let h4 : (a + 0 == a + 4) ≡ false = grind_qf in
         let h5 : (a + 0 == a + 5) ≡ false = grind_qf in
         let h6 : (a + 0 == a + 6) ≡ false = grind_qf in
         let h7 : (a + 0 == a + 7) ≡ false = grind_qf in
         rw (h0, h1, h2, h3, h4, h5, h6, h7) refl)
write64_get_offset mem a v (suc zero) _ =
    Contents-get_write mem (Loc-place (qwordLoc a) v) (a + 1) ∙
    (let h1 : (a + 1 == a + 1) ≡ true = grind_qf in
     let h2 : (a + 1 == a + 2) ≡ false = grind_qf in
     let h3 : (a + 1 == a + 3) ≡ false = grind_qf in
     let h4 : (a + 1 == a + 4) ≡ false = grind_qf in
     let h5 : (a + 1 == a + 5) ≡ false = grind_qf in
     let h6 : (a + 1 == a + 6) ≡ false = grind_qf in
     let h7 : (a + 1 == a + 7) ≡ false = grind_qf in
     rw (h1, h2, h3, h4, h5, h6, h7) refl)
write64_get_offset mem a v (suc (suc zero)) _ =
    Contents-get_write mem (Loc-place (qwordLoc a) v) (a + 2) ∙
    (let h2 : (a + 2 == a + 2) ≡ true = grind_qf in
     let h3 : (a + 2 == a + 3) ≡ false = grind_qf in
     let h4 : (a + 2 == a + 4) ≡ false = grind_qf in
     let h5 : (a + 2 == a + 5) ≡ false = grind_qf in
     let h6 : (a + 2 == a + 6) ≡ false = grind_qf in
     let h7 : (a + 2 == a + 7) ≡ false = grind_qf in
     rw (h2, h3, h4, h5, h6, h7) refl)
write64_get_offset mem a v (suc (suc (suc zero))) _ =
    Contents-get_write mem (Loc-place (qwordLoc a) v) (a + 3) ∙
    (let h3 : (a + 3 == a + 3) ≡ true = grind_qf in
     let h4 : (a + 3 == a + 4) ≡ false = grind_qf in
     let h5 : (a + 3 == a + 5) ≡ false = grind_qf in
     let h6 : (a + 3 == a + 6) ≡ false = grind_qf in
     let h7 : (a + 3 == a + 7) ≡ false = grind_qf in
     rw (h3, h4, h5, h6, h7) refl)
write64_get_offset mem a v (suc (suc (suc (suc zero)))) _ =
    Contents-get_write mem (Loc-place (qwordLoc a) v) (a + 4) ∙
    (let h4 : (a + 4 == a + 4) ≡ true = grind_qf in
     let h5 : (a + 4 == a + 5) ≡ false = grind_qf in
     let h6 : (a + 4 == a + 6) ≡ false = grind_qf in
     let h7 : (a + 4 == a + 7) ≡ false = grind_qf in
     rw (h4, h5, h6, h7) refl)
write64_get_offset mem a v (suc (suc (suc (suc (suc zero))))) _ =
    Contents-get_write mem (Loc-place (qwordLoc a) v) (a + 5) ∙
    (let h5 : (a + 5 == a + 5) ≡ true = grind_qf in
     let h6 : (a + 5 == a + 6) ≡ false = grind_qf in
     let h7 : (a + 5 == a + 7) ≡ false = grind_qf in
     rw (h5, h6, h7) refl)
write64_get_offset mem a v (suc (suc (suc (suc (suc (suc zero)))))) _ =
    Contents-get_write mem (Loc-place (qwordLoc a) v) (a + 6) ∙
    (let h6 : (a + 6 == a + 6) ≡ true = grind_qf in
     let h7 : (a + 6 == a + 7) ≡ false = grind_qf in
     rw (h6, h7) refl)
write64_get_offset mem a v (suc (suc (suc (suc (suc (suc (suc zero))))))) _ =
    Contents-get_write mem (Loc-place (qwordLoc a) v) (a + 7) ∙
    (let h7 : (a + 7 == a + 7) ≡ true = grind_qf in
     rw h7 refl)
write64_get_offset _ _ _ (suc (suc (suc (suc (suc (suc (suc (suc _)))))))) hlt = absurd (omega hlt)

pub ofBytes_lanes64 : (v : Bits 64)
    → Bits.ofBytes 64 [ Bits.lane v 8 0, Bits.lane v 8 1, Bits.lane v 8 2, Bits.lane v 8 3,
                        Bits.lane v 8 4, Bits.lane v 8 5, Bits.lane v 8 6, Bits.lane v 8 7 ] ≡ v
unfolding Bits.ofBytes Bits.ofList Bits.lane Bits.slice Bits.zext BitVec.ofNat BitVec.toNat BitVec.◌|||◌ BitVec.◌<<<◌ BitVec.◌>>>◌ BitVec.setWidth
ofBytes_lanes64 v = BitVec.ext _ v (omega (BitVec.toNat_lt v))

pub read64_write64_same : (mem : Contents) (a : PAddr) (v : Bits 64)
    → read64 (write64 mem a v) a ≡ v
unfolding read64 Contents-read qwordLoc
read64_write64_same mem a v =
    let ha0 : a + 0 ≡ a = omega in
    let h0 : Table.get (write64 mem a v) a ≡ Bits.lane v 8 0 =
      subst (λ x. Table.get (write64 mem a v) x ≡ Bits.lane v 8 0) ha0 (write64_get_offset mem a v 0 omega) in
    let h1 = write64_get_offset mem a v 1 omega in
    let h2 = write64_get_offset mem a v 2 omega in
    let h3 = write64_get_offset mem a v 3 omega in
    let h4 = write64_get_offset mem a v 4 omega in
    let h5 = write64_get_offset mem a v 5 omega in
    let h6 = write64_get_offset mem a v 6 omega in
    let h7 = write64_get_offset mem a v 7 omega in
    rw (h0, h1, h2, h3, h4, h5, h6, h7) (ofBytes_lanes64 v)

pub read64_congr : (m1 m2 : Contents) (a : PAddr)
    → ((k : Nat) → k < 8 → Table.get m1 (a + k) ≡ Table.get m2 (a + k))
    → read64 m1 a ≡ read64 m2 a
unfolding read64 Contents-read qwordLoc
read64_congr m1 m2 a h =
    let ha0 : a + 0 ≡ a = omega in
    let h0 : Table.get m1 a ≡ Table.get m2 a =
      subst (λ x. Table.get m1 x ≡ Table.get m2 x) ha0 (h 0 omega) in
    rw (h0, h 1 omega, h 2 omega, h 3 omega, h 4 omega, h 5 omega, h 6 omega, h 7 omega) refl

pub read64_write64_disjoint : (mem : Contents) (a b : PAddr) (v : Bits 64)
    → ((b + 8 ≤ a) ⊎ (a + 8 ≤ b))
    → read64 (write64 mem a v) b ≡ read64 mem b
read64_write64_disjoint mem a b v hdisj =
    read64_congr (write64 mem a v) mem b λ k hk.
      write64_outside mem a (b + k) v (elim hdisj [ | X86.Init.inl h ↦ X86.Init.inl omega | X86.Init.inr h ↦ X86.Init.inr omega ])

-- 4. Multi-limb positional arithmetic & zero-axiom `adcx` carry-chain algebra
unfoldable pub boolToNat : Bool → Nat
boolToNat true = 1
boolToNat false = 0

unfoldable pub limbsVal : Contents → PAddr → Nat → Nat
limbsVal mem base zero = 0
limbsVal mem base (suc k) = BitVec.toNat (read64 mem base) + 18446744073709551616 * limbsVal mem (base + 8) k

pub limbsVal_congr : (m1 m2 : Contents) (base n : Nat)
    → ((a : PAddr) → base ≤ a → a < base + 8 * n → Table.get m1 a ≡ Table.get m2 a)
    → limbsVal m1 base n ≡ limbsVal m2 base n
unfolding limbsVal
limbsVal_congr m1 m2 base zero h = refl
limbsVal_congr m1 m2 base (suc k) h =
    let hhead : read64 m1 base ≡ read64 m2 base =
      read64_congr m1 m2 base λ j hj. h (base + j) omega omega in
    let htail : limbsVal m1 (base + 8) k ≡ limbsVal m2 (base + 8) k =
      limbsVal_congr m1 m2 (base + 8) k λ a hlo hhi. h a omega omega in
    rw (hhead, htail) refl

pub pow64_step : (k : Nat) → 2 ^ (64 * suc k) ≡ 18446744073709551616 * (2 ^ (64 * k))
pow64_step k =
    let h1 : 64 * suc k ≡ 64 + 64 * k = omega in
    rw h1 (native.Nat.pow-add 2 64 (64 * k))

pub mod64_test_bit : (x i : Nat) → test_bit (x % 18446744073709551616) i ≡ (X86.Init.◌&&◌ (ltb i 64) (test_bit x i))
mod64_test_bit x i = test_bit-mod-two-pow 64 x i

-- Exact 64-bit `adcx` carry identity directly on `X86.Arith.Scalar` (`axioms: none`!)
pub adcx64_carry_bit : (a b : Bits 64) (c : Bool)
    → let sv = BitVec.toNat a + BitVec.toNat b + (if c then 1 else 0) in
      let x = sv % 18446744073709551616 in
      let t = bit_or (bit_and (BitVec.toNat a) (BitVec.toNat b) % 18446744073709551616)
                (bit_and (bit_or (BitVec.toNat a) (BitVec.toNat b) % 18446744073709551616)
                  ((18446744073709551615 - x) % 18446744073709551616) % 18446744073709551616) % 18446744073709551616 in
      beq (t / 9223372036854775808 % 18446744073709551616 % 2) 1 ≡ ltb 18446744073709551615 sv
adcx64_carry_bit a b c =
    let ha : BitVec.toNat a < 18446744073709551616 = BitVec.toNat_lt a in
    let hb : BitVec.toNat b < 18446744073709551616 = BitVec.toNat_lt b in
    let sv = BitVec.toNat a + BitVec.toNat b + (if c then 1 else 0) in
    let x = sv % 18446744073709551616 in
    let t = bit_or (bit_and (BitVec.toNat a) (BitVec.toNat b) % 18446744073709551616)
              (bit_and (bit_or (BitVec.toNat a) (BitVec.toNat b) % 18446744073709551616)
                ((18446744073709551615 - x) % 18446744073709551616) % 18446744073709551616) % 18446744073709551616 in
    let h_msb_a : test_bit (BitVec.toNat a) 63 ≡ ltb 9223372036854775807 (BitVec.toNat a) =
      rw (native.Bits.test_bit_def (BitVec.toNat a) 63) (grind_qf ha) in
    let h_msb_b : test_bit (BitVec.toNat b) 63 ≡ ltb 9223372036854775807 (BitVec.toNat b) =
      rw (native.Bits.test_bit_def (BitVec.toNat b) 63) (grind_qf hb) in
    let h_msb_nx : test_bit ((18446744073709551615 - x) % 18446744073709551616) 63 ≡ ltb x 9223372036854775808 =
      rw (native.Bits.test_bit_def ((18446744073709551615 - x) % 18446744073709551616) 63) grind_qf in
    let ht : test_bit t 63 ≡ ltb 18446744073709551615 sv =
      simp (loop_digit_laws, mod64_test_bit, h_msb_a, h_msb_b, h_msb_nx) (grind_qf (ha, hb)) in
    grind_qf (native.Bits.test_bit_def t 63, ht)

pub adcx64_carry_spec : (a b : Bits 64) (cf : Bool)
    → let x = CarryOp-apply cf a b X86.Syntax.General.CarryOp.adc in
      let cf' = (addFlags a b x (record { cf = cf; pf = false; af = false; zf = false; sf = false; of = false; df = false })).cf in
      BitVec.toNat x + boolToNat cf' * 18446744073709551616
        ≡ BitVec.toNat a + BitVec.toNat b + boolToNat cf
unfolding CarryOp-apply addFlags Bits.ofBool Bits.msb Bits.bit
  BitVec.add BitVec.◌&&&◌ BitVec.◌|||◌ BitVec.~~~◌ BitVec.◌>>>◌ BitVec.getLsbD BitVec.ofNat BitVec.toNat boolToNat
adcx64_carry_spec a b true =
    let ha : BitVec.toNat a < 18446744073709551616 = BitVec.toNat_lt a in
    let hb : BitVec.toNat b < 18446744073709551616 = BitVec.toNat_lt b in
    let hmod : ((BitVec.toNat a + BitVec.toNat b) % 18446744073709551616 + 1) % 18446744073709551616
             ≡ (BitVec.toNat a + BitVec.toNat b + 1) % 18446744073709551616 = omega in
    rw hmod (rw (adcx64_carry_bit a b true) (grind_qf (ha, hb)))
adcx64_carry_spec a b false =
    let ha : BitVec.toNat a < 18446744073709551616 = BitVec.toNat_lt a in
    let hb : BitVec.toNat b < 18446744073709551616 = BitVec.toNat_lt b in
    let hmod : ((BitVec.toNat a + BitVec.toNat b) % 18446744073709551616 + 0) % 18446744073709551616
             ≡ (BitVec.toNat a + BitVec.toNat b + 0) % 18446744073709551616 = omega in
    rw hmod (rw (adcx64_carry_bit a b false) (grind_qf (ha, hb)))

-- 5. Exact flat-64-bit `locate`, `load`, `store` execution theorems directly over Anthropic's `X86`
pub canonical48_of_lt : (a : Nat) → a < 140737488355328
    → canonicalAt 48 (a # 64) ≡ true
unfolding BitVec.◌>>>◌ BitVec.ofNat BitVec.toNat
canonical48_of_lt a ha = grind_qf ha

pub linearAddress_ds_flat64 : (e : Env) (r : Regs) (a : Nat) (kind : AccessKind)
    → Flat64 r → ValidQwordAddr a
    → linearAddress Seg.ds (a # 64) 8 kind e r ≡ ret (a # 64, r)
unfolding linearAddress checkLass X86.Sem.Access.programAccess
  Segmentation.linear Segmentation.flat Segmentation.checked Segmentation.start
  Segmentation.longModeBase Segmentation.canonicalRange Segmentation.canonical
  Segmentation.lassViolation Cr4-linearBits Size32Up-wrap Regs-addressWidth Regs-in64BitMode
  X86.State.Mode.is64Bit
  X86.Sem.Sem.when X86.Sem.Sem.raiseIf X86.Sem.Sem.lift X86.Sem.Sem.regs X86.Sem.Sem.pure
  X86.Sem.Sem.◌>>=◌ Prog.bind
  BitVec.add BitVec.ofNat BitVec.toNat BitVec.setWidth Bits.zext
linearAddress_ds_flat64 e r a AccessKind.read (hmode, hla57, hlass, htags) (_, hbound) =
    let ha64 : a % 18446744073709551616 ≡ a = omega in
    let h0a : (0 + a) % 18446744073709551616 ≡ a = omega in
    let hc1 : canonicalAt 48 (a # 64) ≡ true = canonical48_of_lt a omega in
    let hc2 : canonicalAt 48 ((a + 7) # 64) ≡ true = canonical48_of_lt (a + 7) omega in
    simp (hmode, htags, hla57, hlass, ha64, h0a, hc1, hc2) refl
linearAddress_ds_flat64 e r a AccessKind.write (hmode, hla57, hlass, htags) (_, hbound) =
    let ha64 : a % 18446744073709551616 ≡ a = omega in
    let h0a : (0 + a) % 18446744073709551616 ≡ a = omega in
    let hc1 : canonicalAt 48 (a # 64) ≡ true = canonical48_of_lt a omega in
    let hc2 : canonicalAt 48 ((a + 7) # 64) ≡ true = canonical48_of_lt (a + 7) omega in
    simp (hmode, htags, hla57, hlass, ha64, h0a, hc1, hc2) refl
linearAddress_ds_flat64 e r a AccessKind.execute (hmode, hla57, hlass, htags) (_, hbound) =
    let ha64 : a % 18446744073709551616 ≡ a = omega in
    let h0a : (0 + a) % 18446744073709551616 ≡ a = omega in
    let hc1 : canonicalAt 48 (a # 64) ≡ true = canonical48_of_lt a omega in
    let hc2 : canonicalAt 48 ((a + 7) # 64) ≡ true = canonical48_of_lt (a + 7) omega in
    simp (hmode, hla57, ha64, h0a, hc1, hc2) refl
linearAddress_ds_flat64 e r a AccessKind.shadowRead (hmode, hla57, hlass, htags) (_, hbound) =
    let ha64 : a % 18446744073709551616 ≡ a = omega in
    let h0a : (0 + a) % 18446744073709551616 ≡ a = omega in
    let hc1 : canonicalAt 48 (a # 64) ≡ true = canonical48_of_lt a omega in
    let hc2 : canonicalAt 48 ((a + 7) # 64) ≡ true = canonical48_of_lt (a + 7) omega in
    simp (hmode, htags, hla57, hlass, ha64, h0a, hc1, hc2) refl
linearAddress_ds_flat64 e r a AccessKind.shadowWrite (hmode, hla57, hlass, htags) (_, hbound) =
    let ha64 : a % 18446744073709551616 ≡ a = omega in
    let h0a : (0 + a) % 18446744073709551616 ≡ a = omega in
    let hc1 : canonicalAt 48 (a # 64) ≡ true = canonical48_of_lt a omega in
    let hc2 : canonicalAt 48 ((a + 7) # 64) ≡ true = canonical48_of_lt (a + 7) omega in
    simp (hmode, htags, hla57, hlass, ha64, h0a, hc1, hc2) refl

pub and_false : (b : Bool) → (b && false) ≡ false
and_false true = refl
and_false false = refl

pub checkAlignment_flat64 : (e : Env) (r : Regs) (a : Nat)
    → ValidQwordAddr a
    → checkAlignment (a # 64) 8 e r ≡ ret (tt, r)
unfolding checkAlignment X86.Sem.Sem.when X86.Sem.Sem.regs X86.Sem.Sem.pure X86.Sem.Sem.◌>>=◌
  Prog.bind BitVec.ofNat BitVec.toNat
checkAlignment_flat64 e r a (halign, hbound) =
    let ha64 : a % 18446744073709551616 ≡ a = omega in
    let hmod : (a % 18446744073709551616 % 8 != 0) ≡ false = rw ha64 (grind_qf halign) in
    rw (hmod, and_false (checksAlignment r)) refl

pub runFlat_locatePages64 : (e : Env) (mem : Contents) (r : Regs) (a : Nat) (kind : AccessKind)
    → Flat64 r → ValidQwordAddr a
    → runFlat mem (locatePages (a # 64) 8 kind e r)
      ≡ FlatOutcome.ok (qwordLoc a, r) mem
unfolding X86.Sem.Access.programAccess Regs-addressWidth Regs-in64BitMode X86.State.Mode.is64Bit Size32Up-wrap
  Physical.locate Physical.locateLines Physical.locateInPage Physical.translate
  X86.Sem.Sem.lift X86.Sem.Sem.regs X86.Sem.Sem.pure X86.Sem.Sem.◌>>=◌
  X86.Machine.Prog.request Prog.bind runFlat
  BitVec.ofNat BitVec.toNat BitVec.setWidth Bits.zext
runFlat_locatePages64 e mem r a kind (hmode, _, _, _) (halign, hbound) =
    let ha64 : a % 18446744073709551616 ≡ a = omega in
    let hpage : X86.Init.min 8 (4096 - a % 4096) == 8 ≡ true = grind_qf halign in
    let hline : 8 ≤ᵇ (64 - a % 64) ≡ true = grind_qf halign in
    simp (hmode, ha64, hpage, hline, qwordLoc_range' a) refl

pub runFlat_locate64_ds : (e : Env) (mem : Contents) (r : Regs) (a : Nat) (kind : AccessKind)
    → Flat64 r → ValidQwordAddr a
    → runFlat mem (locate Seg.ds (a # 64) 8 kind e r)
      ≡ FlatOutcome.ok (qwordLoc a, r) mem
unfolding locate linearAligned X86.Sem.Sem.attempt X86.Sem.Sem.detach X86.Sem.Sem.lift
  X86.Machine.Prog.attempt X86.Sem.Sem.pure X86.Sem.Sem.◌>>=◌ Prog.bind
runFlat_locate64_ds e mem r a kind hflat haddr =
    rw (linearAddress_ds_flat64 e r a kind hflat haddr, checkAlignment_flat64 e r a haddr)
      (runFlat_locatePages64 e mem r a kind hflat haddr)

pub runFlat_load64 : (e : Env) (mem : Contents) (r : Regs) (a : Nat)
    → ValidQwordAddr a
    → runFlat mem (load 64 (qwordLoc a) e r)
      ≡ FlatOutcome.ok (read64 mem a, r) mem
unfolding load loadAs Physical.load Physical.loadPieces Physical.loadPiece Physical.split
  Physical.tears Physical.tearing Physical.within
  X86.Sem.Sem.cpu X86.Sem.Sem.lift X86.Sem.Sem.pure X86.Sem.Sem.◌>>=◌
  X86.Machine.Prog.mapM X86.Machine.Prog.request Prog.bind runFlat
  read64 qwordLoc Bits.zext BitVec.◌|||◌ BitVec.◌<<<◌ BitVec.setWidth
  BitVec.ofNat BitVec.toNat
runFlat_load64 e mem r a (halign, _) =
    let hwithin : (a % 8 + 8) ≤ᵇ 8 ≡ true = grind_qf halign in
    rw hwithin (ap (λ v. FlatOutcome.ok (v, r) mem)
      (BitVec.ext _ _ (let hlt = BitVec.toNat_lt (Contents-read mem 64 [ a, a + 1, a + 2, a + 3, a + 4, a + 5, a + 6, a + 7 ]) in
        rw (← mod-eq_of_lt hlt) (eq_of_test_bit-eq _ _ λ i. simp loop_digit_laws grind_qf))))

pub runFlat_store64 : (e : Env) (mem : Contents) (r : Regs) (a : Nat) (v : Bits 64)
    → ValidQwordAddr a
    → runFlat mem (store (qwordLoc a) v e r)
      ≡ FlatOutcome.ok (tt, r) (write64 mem a v)
unfolding store storeAs Physical.store Physical.storePieces Physical.storePiece Physical.mayRepeat
  Physical.split Physical.tears Physical.tearing Physical.within
  X86.Sem.Sem.cpu X86.Sem.Sem.lift X86.Sem.Sem.pure X86.Sem.Sem.◌>>=◌
  X86.Machine.Prog.forM X86.Machine.Prog.request
  Prog.bind runFlat write64 qwordLoc BitVec.◌>>>◌ BitVec.ofNat BitVec.toNat
runFlat_store64 e mem r a v (halign, _) =
    let hwithin : (a % 8 + 8) ≤ᵇ 8 ≡ true = grind_qf halign in
    let hdiv1 : BitVec.toNat v / 1 ≡ BitVec.toNat v = omega in
    let hv0 : BitVec.ofNat 64 (BitVec.toNat v / 1) ≡ v =
      BitVec.ext _ v (rw hdiv1 (mod-eq_of_lt (BitVec.toNat_lt v))) in
    rw (hwithin, hv0) refl

pub zext64_id : (v : Bits 64) → Bits.zext 64 v ≡ v
unfolding Bits.zext BitVec.setWidth BitVec.ofNat BitVec.toNat
zext64_id v = BitVec.ext _ _ (mod-eq_of_lt (BitVec.toNat_lt v))

-- Helper: `eff` address simplification for `[base + disp]`
pub eff_based64 : (b d : Bits 64)
    → Bits.zext 64 (Bits.zext 64 ((b + 0 # 64) + d)) ≡ BitVec.toNat (b + d) # 64
unfolding Bits.zext BitVec.add BitVec.ofNat BitVec.toNat BitVec.setWidth
eff_based64 b d = BitVec.ext _ _ omega

-- 6. Universal `X86.Insn.Instr.dispatch` step theorems for loop instructions (ZERO axioms!)
-- (a) `mov dst, [base + disp]` (64-bit load from DS)
pub stepFlat_mov_load64 : (dst base : Gpr) (disp : Bits 64) (n : Nat) (c : CpuModel) (mem : Contents) (r : Regs)
    → Flat64 r
    → let eff = BitVec.toNat (Table.get r.gpr base + disp) in
      ValidQwordAddr eff
    → stepFlat (Instr.move (Move.mov Size.b64 (TwoOperands.reg (Reg.low dst)
        (RegMemImm.mem (record { seg = Seg.ds; origin = AddrOrigin.regs (some base) none; disp = disp; addressSize = Size16Up.b64 }))))) n c mem r
      ≡ FlatOutcome.ok (record r { rip = r.rip + n # 64; gpr = Table.set r.gpr dst (read64 mem eff) }) mem
unfolding stepFlat X86.Insn.Instr.dispatch X86.Insn.Instr.exec X86.Insn.ExecUnit.enter X86.Insn.ExecUnit.Instr-unit
  X86.Insn.General.Move.run X86.Insn.ReadWrite.TwoOperands-left X86.Insn.ReadWrite.TwoOperands-readRight
  X86.Insn.ReadWrite.RegMemImm-read X86.Insn.ReadWrite.RegMem-read X86.Insn.ReadWrite.RegMem-write
  X86.Insn.ReadWrite.readMem X86.Insn.ReadWrite.locateMem X86.Insn.ReadWrite.effectiveAddress
  X86.Insn.ReadWrite.AddrOrigin-value X86.Insn.ReadWrite.writeReg
  X86.Insn.ReadWrite.writeGpr X86.Sem.Registers.gpr X86.Sem.Registers.setGpr
  X86.Sem.Sem.regs X86.Sem.Sem.modifyRegs X86.Sem.Sem.pure X86.Sem.Sem.◌>>=◌ Size-bytes Prog.bind runFlat
stepFlat_mov_load64 dst base disp n c mem r hflat haddr =
    let e : Env = record { cpu = c; start = r } in
    let r1 : Regs = record r { rip = r.rip + n # 64 } in
    let hflat1 : Flat64 r1 = Flat64_upd r (r.rip + n # 64) r.gpr r.flags hflat in
    let eff = BitVec.toNat (Table.get r.gpr base + disp) in
    let heff = eff_based64 (Table.get r.gpr base) disp in
    let hz = zext64_id (read64 mem eff) in
    rw (heff, runFlat_bind mem _ _, runFlat_bind mem _ _, runFlat_bind mem _ _,
        runFlat_locate64_ds e mem r1 eff AccessKind.read hflat1 haddr,
        runFlat_load64 e mem r1 eff haddr, hz) refl

-- (b) `adcx dst, [base + disp]` (64-bit carry-chain add from DS; preserves OF/ZF/SF/PF/AF!)
pub stepFlat_adcx_mem64 : (dst base : Gpr) (disp : Bits 64) (n : Nat) (c : CpuModel) (mem : Contents) (r : Regs)
    → Flat64 r
    → let eff = BitVec.toNat (Table.get r.gpr base + disp) in
      ValidQwordAddr eff
    → let a = Table.get r.gpr dst in
      let b = read64 mem eff in
      let x = CarryOp-apply r.flags.cf a b X86.Syntax.General.CarryOp.adc in
      let cf' = (addFlags a b x r.flags).cf in
      stepFlat (Instr.arithmetic (Arithmetic.adx AdxOp.adcx Size32Up.b64 (Ndd.inPlace dst)
        (RegMem.mem (record { seg = Seg.ds; origin = AddrOrigin.regs (some base) none; disp = disp; addressSize = Size16Up.b64 })))) n c mem r
      ≡ FlatOutcome.ok (record r { rip = r.rip + n # 64; gpr = Table.set r.gpr dst x; flags = record r.flags { cf = cf' } }) mem
unfolding stepFlat X86.Insn.Instr.dispatch X86.Insn.Instr.exec X86.Insn.ExecUnit.enter X86.Insn.ExecUnit.Instr-unit
  X86.Insn.General.Arithmetic.run X86.Insn.ReadWrite.Ndd-left X86.Insn.ReadWrite.Ndd-write
  X86.Insn.ReadWrite.RegMem-read X86.Insn.ReadWrite.readGpr X86.Insn.ReadWrite.writeGpr
  X86.Insn.ReadWrite.readMem X86.Insn.ReadWrite.locateMem X86.Insn.ReadWrite.effectiveAddress
  X86.Insn.ReadWrite.AddrOrigin-value
  X86.Sem.Registers.gpr X86.Sem.Registers.setGpr X86.Sem.Registers.setFlag
  X86.Sem.Registers.setFlags X86.State.Control.Flags-set
  X86.Sem.Sem.regs X86.Sem.Sem.modifyRegs X86.Sem.Sem.pure X86.Sem.Sem.◌>>=◌
  AdxOp-read AdxOp-flag Size-bytes Prog.bind runFlat
stepFlat_adcx_mem64 dst base disp n c mem r hflat haddr =
    let e : Env = record { cpu = c; start = r } in
    let r1 : Regs = record r { rip = r.rip + n # 64 } in
    let hflat1 : Flat64 r1 = Flat64_upd r (r.rip + n # 64) r.gpr r.flags hflat in
    let eff = BitVec.toNat (Table.get r.gpr base + disp) in
    let heff = eff_based64 (Table.get r.gpr base) disp in
    let ha = zext64_id (Table.get r.gpr dst) in
    let x = CarryOp-apply r.flags.cf (Table.get r.gpr dst) (read64 mem eff) X86.Syntax.General.CarryOp.adc in
    let hx = zext64_id x in
    rw (heff, ha, runFlat_bind mem _ _, runFlat_bind mem _ _, runFlat_bind mem _ _,
        runFlat_locate64_ds e mem r1 eff AccessKind.read hflat1 haddr,
        runFlat_load64 e mem r1 eff haddr, hx) refl

-- (c) `mov [base + disp], src` (64-bit store to DS)
pub stepFlat_mov_store64 : (base src : Gpr) (disp : Bits 64) (n : Nat) (c : CpuModel) (mem : Contents) (r : Regs)
    → Flat64 r
    → let eff = BitVec.toNat (Table.get r.gpr base + disp) in
      ValidQwordAddr eff
    → stepFlat (Instr.move (Move.mov Size.b64 (TwoOperands.mem
        (record { seg = Seg.ds; origin = AddrOrigin.regs (some base) none; disp = disp; addressSize = Size16Up.b64 })
        (X86.Syntax.Operand.RegImm.reg (Reg.low src))))) n c mem r
      ≡ FlatOutcome.ok (record r { rip = r.rip + n # 64 }) (write64 mem eff (Table.get r.gpr src))
unfolding stepFlat X86.Insn.Instr.dispatch X86.Insn.Instr.exec X86.Insn.ExecUnit.enter X86.Insn.ExecUnit.Instr-unit
  X86.Insn.General.Move.run X86.Insn.ReadWrite.TwoOperands-left X86.Insn.ReadWrite.TwoOperands-readRight
  X86.Insn.ReadWrite.RegImm-read X86.Insn.ReadWrite.readReg X86.Insn.ReadWrite.readGpr
  X86.Insn.ReadWrite.RegMem-write X86.Insn.ReadWrite.locateMem
  X86.Insn.ReadWrite.effectiveAddress X86.Insn.ReadWrite.AddrOrigin-value
  X86.Sem.Registers.gpr X86.Sem.Sem.regs X86.Sem.Sem.pure X86.Sem.Sem.◌>>=◌ Size-bytes Prog.bind runFlat
stepFlat_mov_store64 base src disp n c mem r hflat haddr =
    let e : Env = record { cpu = c; start = r } in
    let r1 : Regs = record r { rip = r.rip + n # 64 } in
    let hflat1 : Flat64 r1 = Flat64_upd r (r.rip + n # 64) r.gpr r.flags hflat in
    let eff = BitVec.toNat (Table.get r.gpr base + disp) in
    let heff = eff_based64 (Table.get r.gpr base) disp in
    let hs = zext64_id (Table.get r.gpr src) in
    rw (heff, hs, runFlat_bind mem _ _, runFlat_bind mem _ _,
        runFlat_locate64_ds e mem r1 eff AccessKind.write hflat1 haddr,
        runFlat_store64 e mem r1 eff (Table.get r.gpr src) haddr) refl

-- (d) `lea dst, [base + disp]` (pointer advance; preserves ALL flags including CF!)
pub stepFlat_lea64 : (dst base : Gpr) (disp : Bits 64) (n : Nat) (c : CpuModel) (mem : Contents) (r : Regs)
    → stepFlat (Instr.move (Move.lea Size16Up.b64 dst
        (record { seg = Seg.ds; origin = AddrOrigin.regs (some base) none; disp = disp; addressSize = Size16Up.b64 }))) n c mem r
      ≡ FlatOutcome.ok (record r { rip = r.rip + n # 64; gpr = Table.set r.gpr dst (Table.get r.gpr base + disp) }) mem
unfolding stepFlat X86.Insn.Instr.dispatch X86.Insn.Instr.exec X86.Insn.ExecUnit.enter X86.Insn.ExecUnit.Instr-unit
  X86.Insn.General.Move.run X86.Insn.ReadWrite.effectiveAddress X86.Insn.ReadWrite.AddrOrigin-value
  X86.Insn.ReadWrite.Address-width X86.Insn.ReadWrite.writeGpr X86.Sem.Registers.gpr X86.Sem.Registers.setGpr
  X86.Sem.Sem.regs X86.Sem.Sem.modifyRegs X86.Sem.Sem.pure X86.Sem.Sem.◌>>=◌
  Bits.zext BitVec.add BitVec.ofNat BitVec.toNat BitVec.setWidth Prog.bind runFlat
stepFlat_lea64 dst base disp n c mem r =
    ap (λ v. FlatOutcome.ok (record r { rip = r.rip + n # 64; gpr = Table.set r.gpr dst v }) mem)
      (BitVec.ext _ _ omega)

-- (e) `dec reg` (64-bit decrement; PROVES `flags.cf` is PRESERVED directly from `X86.Insn.Instr.dispatch`!)
pub stepFlat_dec64 : (reg : Gpr) (n : Nat) (c : CpuModel) (mem : Contents) (r : Regs)
    → let old = Table.get r.gpr reg in
      let nv = old - 1 # 64 in
      let fl' = UnaryOp-flags old nv r.flags UnaryOp.dec in
      (fl'.cf ≡ r.flags.cf)
      × (fl'.zf ≡ (nv == 0 # 64))
      × (stepFlat (Instr.arithmetic (Arithmetic.unary UnaryOp.dec Size.b64 (Ndd.inPlace (RmwDest.reg (Reg.low reg))) FlagEffect.set)) n c mem r
          ≡ FlatOutcome.ok (record r { rip = r.rip + n # 64; gpr = Table.set r.gpr reg nv; flags = fl' }) mem)
unfolding stepFlat X86.Insn.Instr.dispatch X86.Insn.Instr.exec X86.Insn.ExecUnit.enter X86.Insn.ExecUnit.Instr-unit
  X86.Insn.General.Arithmetic.run X86.Insn.General.FlagChange.FlagEffect-write X86.Insn.General.FlagChange.write
  X86.Insn.ReadWrite.Ndd-modifyWithFlags X86.Insn.ReadWrite.Ndd-flagsFirst X86.Insn.ReadWrite.RmwDest-flagsFirst
  X86.Insn.ReadWrite.Ndd-modify X86.Insn.ReadWrite.RmwDest-modify X86.Insn.ReadWrite.readReg
  X86.Insn.ReadWrite.readGpr X86.Insn.ReadWrite.writeReg X86.Insn.ReadWrite.writeGpr
  X86.Sem.Registers.gpr X86.Sem.Registers.setGpr X86.Sem.Registers.setFlags
  X86.Sem.Sem.regs X86.Sem.Sem.modifyRegs X86.Sem.Sem.pure X86.Sem.Sem.◌>>=◌ X86.Sem.Sem.◌>>◌
  UnaryOp-apply UnaryOp-flags subFlags resultFlags Bits.zext BitVec.ofNat BitVec.toNat BitVec.setWidth Prog.bind runFlat
stepFlat_dec64 reg n c mem r =
    let h0 : BitVec.ofNat 64 (BitVec.toNat (Table.get r.gpr reg)) ≡ Table.get r.gpr reg =
      BitVec.ext _ _ (mod-eq_of_lt (BitVec.toNat_lt (Table.get r.gpr reg))) in
    let h1 : BitVec.ofNat 64 (BitVec.toNat (Table.get r.gpr reg - 1 # 64)) ≡ Table.get r.gpr reg - 1 # 64 =
      BitVec.ext _ _ (mod-eq_of_lt (BitVec.toNat_lt (Table.get r.gpr reg - 1 # 64))) in
    (refl, refl, rw (h0, h1) refl)

pub ofNat_toNat64 : (v : Bits 64) → BitVec.toNat v # 64 ≡ v
unfolding BitVec.ofNat BitVec.toNat
ofNat_toNat64 v = BitVec.ext _ v (mod-eq_of_lt (BitVec.toNat_lt v))

-- (f) `jne rel` (64-bit conditional back-edge branch directly over `X86.Insn.General.Branch.run`!)
pub linearAddress_cs_exec : (e : Env) (r : Regs) (a : Nat)
    → Flat64 r → ValidCodeAddr a
    → linearAddress Seg.cs (a # 64) 1 AccessKind.execute e r ≡ ret (a # 64, r)
unfolding linearAddress X86.Sem.Access.programAccess
  Segmentation.linear Segmentation.flat Segmentation.checked Segmentation.start
  Segmentation.longModeBase Segmentation.canonicalRange Segmentation.canonical
  Cr4-linearBits Size32Up-wrap Regs-addressWidth Regs-in64BitMode X86.State.Mode.is64Bit
  X86.Sem.Sem.when X86.Sem.Sem.raiseIf X86.Sem.Sem.lift X86.Sem.Sem.regs X86.Sem.Sem.pure
  X86.Sem.Sem.◌>>=◌ Prog.bind
  BitVec.add BitVec.ofNat BitVec.toNat BitVec.setWidth Bits.zext
linearAddress_cs_exec e r a (hmode, hla57, _, _) htarget =
    let ha64 : a % 18446744073709551616 ≡ a = omega in
    let h0a : (0 + a) % 18446744073709551616 ≡ a = omega in
    let hadd0 : a + 0 ≡ a = omega in
    let hc1 : canonicalAt 48 (a # 64) ≡ true = canonical48_of_lt a htarget in
    simp (hmode, hla57, ha64, h0a, hadd0, hc1) refl

pub stepFlat_jne64 : (offset : Bits 64) (n : Nat) (c : CpuModel) (mem : Contents) (r : Regs)
    → Flat64 r
    → ValidCodeAddr (BitVec.toNat (r.rip + n # 64 + offset))
    → stepFlat (Instr.branch (Branch.jcc Cond.notEqual Size16Up.b64 offset)) n c mem r
      ≡ FlatOutcome.ok (record r { rip = if ! r.flags.zf then (r.rip + n # 64 + offset) else (r.rip + n # 64) }) mem
unfolding stepFlat X86.Insn.Instr.dispatch X86.Insn.Instr.exec X86.Insn.ExecUnit.enter X86.Insn.ExecUnit.Instr-unit
  X86.Insn.General.Branch.run X86.Insn.General.Branch.taken X86.Insn.General.Branch.jumpIf
  X86.Insn.General.Branch.jumpTo X86.Insn.General.Branch.relativeTarget
  X86.Sem.Stack.jump X86.Sem.Stack.checkTarget X86.Sem.Access.fence
  Regs-in64BitMode X86.State.Mode.is64Bit
  X86.Sem.Sem.when X86.Sem.Sem.void X86.Sem.Sem.lift X86.Sem.Sem.ask X86.Sem.Sem.regs
  X86.Sem.Sem.modifyRegs X86.Sem.Sem.pure X86.Sem.Sem.◌>>=◌
  X86.Machine.Prog.request Cond-holds X86.Base.Size.Size16Up-size Prog.bind runFlat
stepFlat_jne64 offset n c mem r hflat htarget =
    let tgt = r.rip + n # 64 + offset in
    let hz1 = zext64_id tgt in
    let ht_nat = ofNat_toNat64 tgt in
    elim r.flags.zf as (λ z.
      stepFlat (Instr.branch (Branch.jcc Cond.notEqual Size16Up.b64 offset)) n c mem (record r { flags = record r.flags { zf = z } })
      ≡ FlatOutcome.ok (record r { rip = if ! z then tgt else (r.rip + n # 64); flags = record r.flags { zf = z } }) mem) [
      | true ↦ refl
      | false ↦
        let r1f : Regs = record r { rip = r.rip + n # 64; flags = record r.flags { zf = false } } in
        let hflat1f : Flat64 r1f = Flat64_upd r (r.rip + n # 64) r.gpr (record r.flags { zf = false }) hflat in
        let (hmode1f, _, _, _) = hflat1f in
        let hlin = subst (λ x. linearAddress Seg.cs x 1 AccessKind.execute (record { cpu = c; start = record r { flags = record r.flags { zf = false } } }) r1f ≡ ret (x, r1f)) ht_nat
          (linearAddress_cs_exec (record { cpu = c; start = record r { flags = record r.flags { zf = false } } }) r1f (BitVec.toNat tgt) hflat1f htarget) in
        simp (hmode1f, hz1, hlin) refl
    ]
"""


def adx_add_carry_tail_spec() -> LoopCertSpec:
    """Real assembled `.Ltail` 1-limb carry-chain loop from `synth_adx_add_carry()` (0xcc..0xe5)."""
    return LoopCertSpec(
        name="AdxAddCarryTail1",
        family="adx_add_carry_tail",
        stride=1,
        body_hex=(
            "4c8b06",        # mov r8, [rsi]
            "664c0f38f607",  # adcx r8, [rdi]
            "4c8907",        # mov [rdi], r8
            "488d7608",      # lea rsi, [rsi + 8]
            "488d7f08",      # lea rdi, [rdi + 8]
            "49ffc9",        # dec r9
            "75e7",          # jne 0xcc (-25)
        ),
        body_asm=(
            "mov r8, [rsi]",
            "adcx r8, [rdi]",
            "mov [rdi], r8",
            "lea rsi, [rsi + 8]",
            "lea rdi, [rdi + 8]",
            "dec r9",
            "jne .Ltail",
        ),
        loop_rip=0xCC,
        exit_rip=0xE5,
        dst_reg="rdi",
        src_reg="rsi",
        cnt_reg="r9",
        tmp_reg="r8",
        features=("adx",),
    )


def adx_add_carry_loop8_spec() -> LoopCertSpec:
    """Real assembled `.Lloop` 8-limb unrolled carry-chain loop from `synth_adx_add_carry(unroll=8)` (0x30..0xb6)."""
    return LoopCertSpec(
        name="AdxAddCarryLoop8",
        family="adx_add_carry_loop8",
        stride=8,
        body_hex=(
            "4c8b06",          # mov r8, [rsi]
            "664c0f38f607",    # adcx r8, [rdi]
            "4c8907",          # mov [rdi], r8
            "4c8b4608",        # mov r8, [rsi + 8]
            "664c0f38f64708",  # adcx r8, [rdi + 8]
            "4c894708",        # mov [rdi + 8], r8
            "4c8b4610",        # mov r8, [rsi + 16]
            "664c0f38f64710",  # adcx r8, [rdi + 16]
            "4c894710",        # mov [rdi + 16], r8
            "4c8b4618",        # mov r8, [rsi + 24]
            "664c0f38f64718",  # adcx r8, [rdi + 24]
            "4c894718",        # mov [rdi + 24], r8
            "4c8b4620",        # mov r8, [rsi + 32]
            "664c0f38f64720",  # adcx r8, [rdi + 32]
            "4c894720",        # mov [rdi + 32], r8
            "4c8b4628",        # mov r8, [rsi + 40]
            "664c0f38f64728",  # adcx r8, [rdi + 40]
            "4c894728",        # mov [rdi + 40], r8
            "4c8b4630",        # mov r8, [rsi + 48]
            "664c0f38f64730",  # adcx r8, [rdi + 48]
            "4c894730",        # mov [rdi + 48], r8
            "4c8b4638",        # mov r8, [rsi + 56]
            "664c0f38f64738",  # adcx r8, [rdi + 56]
            "4c894738",        # mov [rdi + 56], r8
            "488d7640",        # lea rsi, [rsi + 64]
            "488d7f40",        # lea rdi, [rdi + 64]
            "48ffca",          # dec rdx
            "0f857affffff",    # jne 0x30 (-134)
        ),
        body_asm=(
            "mov r8, [rsi]",
            "adcx r8, [rdi]",
            "mov [rdi], r8",
            "mov r8, [rsi + 8]",
            "adcx r8, [rdi + 8]",
            "mov [rdi + 8], r8",
            "mov r8, [rsi + 16]",
            "adcx r8, [rdi + 16]",
            "mov [rdi + 16], r8",
            "mov r8, [rsi + 24]",
            "adcx r8, [rdi + 24]",
            "mov [rdi + 24], r8",
            "mov r8, [rsi + 32]",
            "adcx r8, [rdi + 32]",
            "mov [rdi + 32], r8",
            "mov r8, [rsi + 40]",
            "adcx r8, [rdi + 40]",
            "mov [rdi + 40], r8",
            "mov r8, [rsi + 48]",
            "adcx r8, [rdi + 48]",
            "mov [rdi + 48], r8",
            "mov r8, [rsi + 56]",
            "adcx r8, [rdi + 56]",
            "mov [rdi + 56], r8",
            "lea rsi, [rsi + 64]",
            "lea rdi, [rdi + 64]",
            "dec rdx",
            "jne .Lloop",
        ),
        loop_rip=0x30,
        exit_rip=0xB6,
        dst_reg="rdi",
        src_reg="rsi",
        cnt_reg="rdx",
        tmp_reg="r8",
        features=("adx",),
    )


def mutated_sub_clobbers_cf_trap_spec() -> LoopCertSpec:
    """Adversarial trap: mutating `dec r9` (49ffc9) -> `sub r9, 1` (4983e901) clobbers CF! MUST FAIL AnTT."""
    return LoopCertSpec(
        name="TrapSubClobbersCf",
        family="adx_add_carry_tail_trap_cf",
        stride=1,
        body_hex=(
            "4c8b06",        # mov r8, [rsi]
            "664c0f38f607",  # adcx r8, [rdi]
            "4c8907",        # mov [rdi], r8
            "488d7608",      # lea rsi, [rsi + 8]
            "488d7f08",      # lea rdi, [rdi + 8]
            "4983e901",      # MUTATED: sub r9, 1 (CLOBBERS CF!)
            "75e6",          # jne 0xcc (-26)
        ),
        body_asm=(
            "mov r8, [rsi]",
            "adcx r8, [rdi]",
            "mov [rdi], r8",
            "lea rsi, [rsi + 8]",
            "lea rdi, [rdi + 8]",
            "sub r9, 1",
            "jne .Ltail",
        ),
        loop_rip=0xCC,
        exit_rip=0xE6,
        dst_reg="rdi",
        src_reg="rsi",
        cnt_reg="r9",
        tmp_reg="r8",
        features=("adx",),
    )


def mutated_wrong_stride_trap_spec() -> LoopCertSpec:
    """Adversarial trap: mutating `lea rdi, [rdi + 8]` -> `lea rdi, [rdi + 16]`! MUST FAIL AnTT."""
    return LoopCertSpec(
        name="TrapWrongStride",
        family="adx_add_carry_tail_trap_stride",
        stride=1,
        body_hex=(
            "4c8b06",        # mov r8, [rsi]
            "664c0f38f607",  # adcx r8, [rdi]
            "4c8907",        # mov [rdi], r8
            "488d7608",      # lea rsi, [rsi + 8]
            "488d7f10",      # MUTATED: lea rdi, [rdi + 16] (WRONG STRIDE!)
            "49ffc9",        # dec r9
            "75e7",          # jne 0xcc (-25)
        ),
        body_asm=(
            "mov r8, [rsi]",
            "adcx r8, [rdi]",
            "mov [rdi], r8",
            "lea rsi, [rsi + 8]",
            "lea rdi, [rdi + 16]",
            "dec r9",
            "jne .Ltail",
        ),
        loop_rip=0xCC,
        exit_rip=0xE5,
        dst_reg="rdi",
        src_reg="rsi",
        cnt_reg="r9",
        tmp_reg="r8",
        features=("adx",),
    )


def _generate_carry_loop_module(spec: LoopCertSpec) -> str:
    """Generate a complete zero-axiom AnTT module proving ∀ n : Nat for an ADX carry-chain loop."""
    s = spec.stride
    assert len(spec.body_hex) == 3 * s + 4, f"expected 3*stride+4 insns, got {len(spec.body_hex)}"
    feats = ", ".join(f"Feature.{f}" for f in sorted(set(spec.features) | {"cmov"}))
    dialect = f"(baseline Mode.long64 [ {feats} ])"

    lines: List[str] = [
        f"-- Auto-generated Arbitrary-Length (∀ n : Nat) Loop Theorem for `{spec.name}` (`axioms: none`)",
        f"use {PACKAGE}.LoopPrelude.{{",
        "  Flat64, Flat64_upd, FlatOutcome, ValidCodeAddr, ValidQwordAddr, adcx64_carry_spec, boolToNat,",
        "  limbsVal, limbsVal_congr, pow64_step, read64, read64_congr, read64_write64_disjoint, read64_write64_same,",
        "  rest, set_overwrite, stepFlat, stepFlat_adcx_mem64, stepFlat_dec64, stepFlat_jne64, stepFlat_lea64,",
        "  stepFlat_mov_load64, stepFlat_mov_store64, write64, write64_outside,",
        "}",
        "use X86.Arith.Scalar.{CarryOp-apply, UnaryOp-flags, addFlags}",
        "use X86.Base.Address.{Contents, PAddr}",
        "use X86.Base.Bits.{Bits}",
        "use X86.Base.Size.{Size, Size16Up, Size32Up}",
        "use X86.Base.Table",
        "use X86.Config.Config.{CpuModel}",
        "use X86.Config.Feature",
        "use X86.Decode.Encodable.{decodeBytes}",
        "use X86.Encode.Portable.{baseline}",
        "use X86.Init.{",
        "  Bool, Nat, Option, [], addBits, addNat, eqBits, eqNat, false, modNat, mulNat, none, refl, some,",
        "  subBits, suc, true, zero, !◌, if◌then◌else◌, ◌#◌, ◌%◌, ◌*◌, ◌+◌, ◌-◌, ◌==◌, ◌^◌, ◌∷◌, ◌≡◌, ◌⊎◌,",
        "}",
        "use X86.State.Control.{Flags}",
        "use X86.State.Mode.{Mode}",
        "use X86.State.Regs.{Gpr, Regs, Seg, eqGpr}",
        "use X86.State.Regs.Gpr.{r12, r13, r14, r15, r8, r9, rax, rbp, rbx, rcx, rdi, rdx, rsi, rsp}",
        "use X86.Std.BitVec",
        "use X86.Syntax.General.{AdxOp, Arithmetic, Branch, CarryOp, FlagEffect, Move, UnaryOp}",
        "use X86.Syntax.Instr.{Instr}",
        "use X86.Syntax.Operand.{AddrOrigin, Cond, Ndd, Reg, RegImm, RegMem, RegMemImm, RmwDest, TwoOperands}",
        "use std.Path.{ap, subst, sym, ◌∙◌}",
        "from Prim.Native.Nat use ◌<◌, ◌≤◌",
        "",
        "-- ============================================================================",
        "-- Layer 1: Exact Machine-Code Decode Theorem for Every Instruction in Loop Body",
        "-- ============================================================================",
    ]

    insn_lens: List[int] = []
    for idx, hx in enumerate(spec.body_hex):
        bstr, blen = _bytes_antt(hx)
        insn_lens.append(blen)
        lines += [
            f"unfoldable pub dec_{idx} : (i : Instr) × (decodeBytes {dialect} {bstr} ≡ some i)",
            "unfolding X86.Proofs.Unfold.all",
            f"dec_{idx} = (_, refl)",
            "",
        ]

    # Exact structural match theorems verifying each decoded instruction matches the expected ISA op!
    # (For mutated traps like `sub r9, 1` or `lea rdi, [rdi+16]`, these structural checks MUST FAIL AnTT!)
    lines += [
        "-- Structural ISA-decode match proofs (fail immediately on mutated machine code!)",
    ]
    for lane in range(s):
        disp = 8 * lane
        i_ld, i_adcx, i_st = 3 * lane, 3 * lane + 1, 3 * lane + 2
        lines += [
            f"pub match_ld_{lane} : dec_{i_ld}.0 ≡ Instr.move (Move.mov Size.b64 (TwoOperands.reg (Reg.low {spec.tmp_reg}) (RegMemImm.mem (record {{ seg = Seg.ds; origin = AddrOrigin.regs (some {spec.src_reg}) none; disp = {disp} # 64; addressSize = Size16Up.b64 }}))))",
            f"unfolding {PACKAGE}.UnfoldDecode.all dec_{i_ld}",
            f"match_ld_{lane} = refl",
            "",
            f"pub match_adcx_{lane} : dec_{i_adcx}.0 ≡ Instr.arithmetic (Arithmetic.adx AdxOp.adcx Size32Up.b64 (Ndd.inPlace {spec.tmp_reg}) (RegMem.mem (record {{ seg = Seg.ds; origin = AddrOrigin.regs (some {spec.dst_reg}) none; disp = {disp} # 64; addressSize = Size16Up.b64 }})))",
            f"unfolding {PACKAGE}.UnfoldDecode.all dec_{i_adcx}",
            f"match_adcx_{lane} = refl",
            "",
            f"pub match_st_{lane} : dec_{i_st}.0 ≡ Instr.move (Move.mov Size.b64 (TwoOperands.mem (record {{ seg = Seg.ds; origin = AddrOrigin.regs (some {spec.dst_reg}) none; disp = {disp} # 64; addressSize = Size16Up.b64 }}) (RegImm.reg (Reg.low {spec.tmp_reg}))))",
            f"unfolding {PACKAGE}.UnfoldDecode.all dec_{i_st}",
            f"match_st_{lane} = refl",
            "",
        ]
    i_lea_s, i_lea_d, i_dec, i_jne = 3 * s, 3 * s + 1, 3 * s + 2, 3 * s + 3
    stride_bytes = 8 * s
    body_bytes = sum(insn_lens)
    jne_rel_u64 = (1 << 64) - body_bytes  # 2's complement negative offset back to loop_rip!
    lines += [
        f"pub match_lea_src : dec_{i_lea_s}.0 ≡ Instr.move (Move.lea Size16Up.b64 {spec.src_reg} (record {{ seg = Seg.ds; origin = AddrOrigin.regs (some {spec.src_reg}) none; disp = {stride_bytes} # 64; addressSize = Size16Up.b64 }}))",
        f"unfolding {PACKAGE}.UnfoldDecode.all dec_{i_lea_s}",
        "match_lea_src = refl",
        "",
        f"pub match_lea_dst : dec_{i_lea_d}.0 ≡ Instr.move (Move.lea Size16Up.b64 {spec.dst_reg} (record {{ seg = Seg.ds; origin = AddrOrigin.regs (some {spec.dst_reg}) none; disp = {stride_bytes} # 64; addressSize = Size16Up.b64 }}))",
        f"unfolding {PACKAGE}.UnfoldDecode.all dec_{i_lea_d}",
        "match_lea_dst = refl",
        "",
        f"pub match_dec_cnt : dec_{i_dec}.0 ≡ Instr.arithmetic (Arithmetic.unary UnaryOp.dec Size.b64 (Ndd.inPlace (RmwDest.reg (Reg.low {spec.cnt_reg}))) FlagEffect.set)",
        f"unfolding {PACKAGE}.UnfoldDecode.all dec_{i_dec}",
        "match_dec_cnt = refl",
        "",
        f"pub match_jne : dec_{i_jne}.0 ≡ Instr.branch (Branch.jcc Cond.notEqual Size16Up.b64 ({jne_rel_u64} # 64))",
        f"unfolding {PACKAGE}.UnfoldDecode.all dec_{i_jne}",
        "match_jne = refl",
        "",
        "-- ============================================================================",
        "-- Sequential Decoded Loop Iteration & Arbitrary-Length (`∀ n : Nat`) Executor",
        "-- ============================================================================",
        "unfoldable pub seqFlat : FlatOutcome Regs → (Contents → Regs → FlatOutcome Regs) → FlatOutcome Regs",
        "seqFlat (FlatOutcome.ok r m) f = f m r",
        "seqFlat FlatOutcome.fault _ = FlatOutcome.fault",
        "",
        "unfoldable pub execIter : CpuModel → Contents → Regs → FlatOutcome Regs",
        "execIter c mem r =",
    ]
    # Chain all 3*s + 4 decoded instructions sequentially via `seqFlat`!
    expr = f"stepFlat dec_0.0 {insn_lens[0]} c mem r"
    for idx in range(1, len(spec.body_hex)):
        expr = f"seqFlat ({expr}) (λ m{idx} r{idx}. stepFlat dec_{idx}.0 {insn_lens[idx]} c m{idx} r{idx})"
    lines += [
        f"    {expr}",
        "",
        "unfoldable pub execLoop : Nat → CpuModel → Contents → Regs → FlatOutcome Regs",
        "execLoop zero c mem r = FlatOutcome.ok r mem",
        "execLoop (suc k) c mem r = seqFlat (execIter c mem r) (λ m' r'. execLoop k c m' r')",
        "",
        "-- Valid disjoint memory layout for `n` iterations (`stride * n` 64-bit limbs)",
        "abbrev pub ValidSlice : (dst src n : Nat) → Type 0",
        f"ValidSlice dst src n = (dst % 8 ≡ 0) × (src % 8 ≡ 0) × (dst + {stride_bytes} * n < 140737488355328) × (src + {stride_bytes} * n < 140737488355328) × ((dst + {stride_bytes} * n ≤ src) ⊎ (src + {stride_bytes} * n ≤ dst))",
        "",
        "-- Callee-saved GPR preservation predicate (SysV x86-64 ABI)",
        "abbrev pub CalleeSavedEq : (r1 r2 : Regs) → Type 0",
        "CalleeSavedEq r1 r2 = " + " × ".join(f"(Table.get r1.gpr {g} ≡ Table.get r2.gpr {g})" for g in spec.callee_saved),
        "",
        "pub calleeSaved_refl : (r : Regs) → CalleeSavedEq r r",
        "calleeSaved_refl r = (" + ", ".join(["refl"] * len(spec.callee_saved)) + ")",
        "",
        "pub calleeSaved_trans : (r1 r2 r3 : Regs) → CalleeSavedEq r1 r2 → CalleeSavedEq r2 r3 → CalleeSavedEq r1 r3",
        "calleeSaved_trans r1 r2 r3 ("
        + ", ".join(f"a{i}" for i in range(len(spec.callee_saved)))
        + ") ("
        + ", ".join(f"b{i}" for i in range(len(spec.callee_saved)))
        + ") = ("
        + ", ".join(f"a{i} ∙ b{i}" for i in range(len(spec.callee_saved)))
        + ")",
        "",
    ]

    # Define single-iteration functional state transition (explicit closed form for induction!)
    lines += [
        "-- Pure mathematical description of 1 stride-`s` carry-chain update on `(mem, cf)`",
        "unfoldable pub carryStep1 : Contents → PAddr → PAddr → Bool → (Contents × Bool)",
        "carryStep1 mem d s cf =",
        "    let a = read64 mem s in",
        "    let b = read64 mem d in",
        "    let x = CarryOp-apply cf a b CarryOp.adc in",
        "    let cf' = (addFlags a b x (record { cf = cf; pf = false; af = false; zf = false; sf = false; of = false; df = false })).cf in",
        "    (write64 mem d x, cf')",
        "",
        "pub addFlags_cf_only : (a b x : Bits 64) (f1 f2 : Flags)",
        "    → (addFlags a b x f1).cf ≡ (addFlags a b x f2).cf",
        "unfolding addFlags",
        "addFlags_cf_only a b x f1 f2 = refl",
        "",
        "-- Single-lane (`mov; adcx; mov`) decoded step lemma directly over `X86.Insn.Instr.dispatch`!",
        "pub step_lane : (disp : Nat) (n_ld n_adcx n_st : Nat) (c : CpuModel) (mem : Contents) (r : Regs)",
        "    (dst src : Nat)",
        f"    → Flat64 r → Table.get r.gpr {spec.dst_reg} ≡ dst # 64 → Table.get r.gpr {spec.src_reg} ≡ src # 64",
        "    → ValidQwordAddr (dst + disp) → ValidQwordAddr (src + disp)",
        "    → ((dst + disp + 8 ≤ src + disp) ⊎ (src + disp + 8 ≤ dst + disp))",
        "    → let i_ld = Instr.move (Move.mov Size.b64 (TwoOperands.reg (Reg.low " + spec.tmp_reg + ") (RegMemImm.mem (record { seg = Seg.ds; origin = AddrOrigin.regs (some " + spec.src_reg + ") none; disp = disp # 64; addressSize = Size16Up.b64 })))) in",
        "      let i_ad = Instr.arithmetic (Arithmetic.adx AdxOp.adcx Size32Up.b64 (Ndd.inPlace " + spec.tmp_reg + ") (RegMem.mem (record { seg = Seg.ds; origin = AddrOrigin.regs (some " + spec.dst_reg + ") none; disp = disp # 64; addressSize = Size16Up.b64 }))) in",
        "      let i_st = Instr.move (Move.mov Size.b64 (TwoOperands.mem (record { seg = Seg.ds; origin = AddrOrigin.regs (some " + spec.dst_reg + ") none; disp = disp # 64; addressSize = Size16Up.b64 }) (RegImm.reg (Reg.low " + spec.tmp_reg + ")))) in",
        "      let res = carryStep1 mem (dst + disp) (src + disp) r.flags.cf in",
        "      seqFlat (seqFlat (stepFlat i_ld n_ld c mem r) (λ m1 r1. stepFlat i_ad n_adcx c m1 r1)) (λ m2 r2. stepFlat i_st n_st c m2 r2)",
        f"      ≡ FlatOutcome.ok (record r {{ rip = r.rip + n_ld # 64 + n_adcx # 64 + n_st # 64; gpr = Table.set r.gpr {spec.tmp_reg} (CarryOp-apply r.flags.cf (read64 mem (src + disp)) (read64 mem (dst + disp)) CarryOp.adc); flags = record r.flags {{ cf = res.1 }} }}) res.0",
        "unfolding seqFlat carryStep1 BitVec.add BitVec.ofNat BitVec.toNat",
        "step_lane disp n_ld n_adcx n_st c mem r dst src hflat hdst hsrc hvd hvs _ =",
        "    let hds_eq : BitVec.toNat (Table.get r.gpr " + spec.src_reg + " + disp # 64) ≡ src + disp =",
        "      rw hsrc omega in",
        "    let hdd_eq : BitVec.toNat (Table.get r.gpr " + spec.dst_reg + " + disp # 64) ≡ dst + disp =",
        "      rw hdst omega in",
        "    let hld = stepFlat_mov_load64 " + spec.tmp_reg + " " + spec.src_reg + " (disp # 64) n_ld c mem r hflat (subst ValidQwordAddr (sym hds_eq) hvs) in",
        "    let r1 : Regs = record r { rip = r.rip + n_ld # 64; gpr = Table.set r.gpr " + spec.tmp_reg + " (read64 mem (src + disp)) } in",
        "    let hflat1 : Flat64 r1 = Flat64_upd r (r.rip + n_ld # 64) (Table.set r.gpr " + spec.tmp_reg + " (read64 mem (src + disp))) r.flags hflat in",
        "    let hdd_r1 : BitVec.toNat (Table.get r1.gpr " + spec.dst_reg + " + disp # 64) ≡ dst + disp =",
        "      rw (Table.get_set r.gpr " + spec.tmp_reg + " " + spec.dst_reg + " (read64 mem (src + disp))) hdd_eq in",
        "    let had = stepFlat_adcx_mem64 " + spec.tmp_reg + " " + spec.dst_reg + " (disp # 64) n_adcx c mem r1 hflat1 (subst ValidQwordAddr (sym hdd_r1) hvd) in",
        "    let x = CarryOp-apply r.flags.cf (read64 mem (src + disp)) (read64 mem (dst + disp)) CarryOp.adc in",
        "    let cf1 = (addFlags (read64 mem (src + disp)) (read64 mem (dst + disp)) x r.flags).cf in",
        "    let r2 : Regs = record r1 { rip = r1.rip + n_adcx # 64; gpr = Table.set r1.gpr " + spec.tmp_reg + " x; flags = record r.flags { cf = cf1 } } in",
        "    let hflat2 : Flat64 r2 = Flat64_upd r (r1.rip + n_adcx # 64) (Table.set r1.gpr " + spec.tmp_reg + " x) (record r.flags { cf = cf1 }) hflat in",
        "    let hdd_r2 : BitVec.toNat (Table.get r2.gpr " + spec.dst_reg + " + disp # 64) ≡ dst + disp =",
        "      rw (Table.get_set r1.gpr " + spec.tmp_reg + " " + spec.dst_reg + " x) hdd_r1 in",
        "    let hst = stepFlat_mov_store64 " + spec.dst_reg + " " + spec.tmp_reg + " (disp # 64) n_st c mem r2 hflat2 (subst ValidQwordAddr (sym hdd_r2) hvd) in",
        "    let hset2 = set_overwrite r.gpr " + spec.tmp_reg + " (read64 mem (src + disp)) x in",
        "    let hget_tmp1 : Table.get r1.gpr " + spec.tmp_reg + " ≡ read64 mem (src + disp) = Table.get_set r.gpr " + spec.tmp_reg + " " + spec.tmp_reg + " (read64 mem (src + disp)) in",
        "    let hget_tmp2 : Table.get r2.gpr " + spec.tmp_reg + " ≡ x = Table.get_set r1.gpr " + spec.tmp_reg + " " + spec.tmp_reg + " x in",
        "    rw (hld, hds_eq, had, hdd_r1, hget_tmp1, hst, hdd_r2, hget_tmp2, hset2, addFlags_cf_only (read64 mem (src + disp)) (read64 mem (dst + disp)) x r.flags (record { cf = r.flags.cf; pf = false; af = false; zf = false; sf = false; of = false; df = false })) refl",
        "",
    ]

    # Single-iteration `step_iter` theorem!
    lines += [
        "-- ============================================================================",
        "-- Layer 2: Exact Single-Iteration Inductive Preservation Theorem (`step_iter`)",
        "-- ============================================================================",
        "unfoldable pub carryStepStride : Contents → PAddr → PAddr → Bool → (Contents × Bool)",
        "carryStepStride mem d s cf =",
    ]
    c_m, c_cf = "mem", "cf"
    for lane in range(s):
        d_l = "d" if lane == 0 else f"(d + {8 * lane})"
        s_l = "s" if lane == 0 else f"(s + {8 * lane})"
        lines.append(f"    let p{lane} = carryStep1 {c_m} {d_l} {s_l} {c_cf} in")
        c_m, c_cf = f"p{lane}.0", f"p{lane}.1"
    lines += [
        f"    ({c_m}, {c_cf})",
        "",
        "-- Single-lane algebraic + disjoint-memory lemma",
        "pub carryStep1_props : (mem : Contents) (d s : PAddr) (cf : Bool)",
        "    → ((d + 8 ≤ s) ⊎ (s + 8 ≤ d))",
        "    → let p = carryStep1 mem d s cf in",
        "      (BitVec.toNat (read64 p.0 d) + boolToNat p.1 * 18446744073709551616",
        "        ≡ BitVec.toNat (read64 mem d) + BitVec.toNat (read64 mem s) + boolToNat cf)",
        "      × ((a : PAddr) → ((a < d) ⊎ (d + 8 ≤ a)) → Table.get p.0 a ≡ Table.get mem a)",
        "unfolding carryStep1",
        "carryStep1_props mem d s cf _ =",
        "    let a = read64 mem s in",
        "    let b = read64 mem d in",
        "    let x = CarryOp-apply cf a b CarryOp.adc in",
        "    let hread : read64 (write64 mem d x) d ≡ x = read64_write64_same mem d x in",
        "    let harith = adcx64_carry_spec a b cf in",
        "    (rw hread (harith ∙ omega), λ addr hout. write64_outside mem d addr x hout)",
        "",
        "-- Stride-`s` algebraic + outside-memory preservation lemma",
        "pub carryStepStride_props : (mem : Contents) (d s : PAddr) (cf : Bool)",
        f"    → ((d + {stride_bytes} ≤ s) ⊎ (s + {stride_bytes} ≤ d))",
        "    → let p = carryStepStride mem d s cf in",
        f"      (limbsVal p.0 d {s} + boolToNat p.1 * (2 ^ (64 * {s}))",
        f"        ≡ limbsVal mem d {s} + limbsVal mem s {s} + boolToNat cf)",
        f"      × ((a : PAddr) → ((a < d) ⊎ (d + {stride_bytes} ≤ a)) → Table.get p.0 a ≡ Table.get mem a)",
        "unfolding carryStepStride limbsVal",
        "carryStepStride_props mem d s cf hdisj =",
    ]
    # Prove carryStepStride_props cleanly for s=1 or s=8 by chaining carryStep1_props!
    c_m, c_cf = "mem", "cf"
    for lane in range(s):
        d_l = "d" if lane == 0 else f"(d + {8 * lane})"
        s_l = "s" if lane == 0 else f"(s + {8 * lane})"
        lines.append(f"    let p{lane} = carryStep1 {c_m} {d_l} {s_l} {c_cf} in")
        lines.append(
            f"    let hp{lane} = carryStep1_props {c_m} {d_l} {s_l} {c_cf} (elim hdisj [ | X86.Init.inl h ↦ X86.Init.inl omega | X86.Init.inr h ↦ X86.Init.inr omega ]) in"
        )
        c_m, c_cf = f"p{lane}.0", f"p{lane}.1"

    # Outside-memory preservation across all `s` writes (`p_{s-1} -> p_{s-2} -> ... -> mem`)
    out_chain = "refl"
    for lane in reversed(range(s)):
        step_out = f"(hp{lane}.1 addr (elim hout [ | X86.Init.inl h ↦ X86.Init.inl omega | X86.Init.inr h ↦ X86.Init.inr omega ]))"
        out_chain = step_out if out_chain == "refl" else f"{out_chain} ∙ {step_out}"

    # Read-preservation of earlier dst lanes & all src lanes across later writes
    lines.append(f"    let hout_all : (addr : PAddr) → ((addr < d) ⊎ (d + {stride_bytes} ≤ addr)) → Table.get {c_m} addr ≡ Table.get mem addr = λ addr hout. {out_chain} in")

    if s == 1:
        lines += [
            "    let harith : limbsVal p0.0 d 1 + boolToNat p0.1 * (2 ^ (64 * 1)) ≡ limbsVal mem d 1 + limbsVal mem s 1 + boolToNat cf =",
            "      omega hp0.0 in",
            "    (harith, hout_all)",
        ]
    else:
        # For s=8: show read64 of every written lane k in p7.0 equals read64 in pk.0,
        # and read64 of every input lane k in p_{k-1}.0 equals read64 in mem!
        for lane in range(s):
            d_l = "d" if lane == 0 else f"(d + {8 * lane})"
            s_l = "s" if lane == 0 else f"(s + {8 * lane})"
            if lane == s - 1:
                lines.append(f"    let hfin_d{lane} : read64 {c_m} {d_l} ≡ read64 p{lane}.0 {d_l} = refl in")
            else:
                chain_d = []
                for nxt in range(s - 1, lane, -1):
                    chain_d.append(
                        f"read64_congr p{nxt}.0 p{nxt-1}.0 {d_l} (λ j hj. hp{nxt}.1 ({d_l} + j) (X86.Init.inl omega))"
                    )
                lines.append(f"    let hfin_d{lane} : read64 {c_m} {d_l} ≡ read64 p{lane}.0 {d_l} = {' ∙ '.join(chain_d)} in")
            if lane == 0:
                lines.append(f"    let hpre_d0 : read64 mem d ≡ read64 mem d = refl in")
                lines.append(f"    let hpre_s0 : read64 mem s ≡ read64 mem s = refl in")
            else:
                chain_pd, chain_ps = [], []
                for prv in range(lane - 1, -1, -1):
                    pm_prev = "mem" if prv == 0 else f"p{prv-1}.0"
                    chain_pd.append(
                        f"read64_congr p{prv}.0 {pm_prev} {d_l} (λ j hj. hp{prv}.1 ({d_l} + j) (X86.Init.inr omega))"
                    )
                    chain_ps.append(
                        f"read64_congr p{prv}.0 {pm_prev} {s_l} (λ j hj. hp{prv}.1 ({s_l} + j) (elim hdisj [ | X86.Init.inl h ↦ X86.Init.inr omega | X86.Init.inr h ↦ X86.Init.inl omega ]))"
                    )
                lines.append(f"    let hpre_d{lane} : read64 p{lane-1}.0 {d_l} ≡ read64 mem {d_l} = {' ∙ '.join(chain_pd)} in")
                lines.append(f"    let hpre_s{lane} : read64 p{lane-1}.0 {s_l} ≡ read64 mem {s_l} = {' ∙ '.join(chain_ps)} in")
            lines.append(
                f"    let heq{lane} : BitVec.toNat (read64 {c_m} {d_l}) + boolToNat p{lane}.1 * 18446744073709551616"
                f" ≡ BitVec.toNat (read64 mem {d_l}) + BitVec.toNat (read64 mem {s_l}) + boolToNat {'cf' if lane == 0 else f'p{lane-1}.1'} ="
                f" rw (hfin_d{lane}, ← hpre_d{lane}, ← hpre_s{lane}) hp{lane}.0 in"
            )
        eq_list = ", ".join(f"heq{lane}" for lane in range(s))
        lines += [
            f"    let harith : limbsVal {c_m} d {s} + boolToNat {c_cf} * (2 ^ (64 * {s})) ≡ limbsVal mem d {s} + limbsVal mem s {s} + boolToNat cf =",
            "      let ha2 : d + 8 + 8 ≡ d + 16 = omega in let ha3 : d + 16 + 8 ≡ d + 24 = omega in",
            "      let ha4 : d + 24 + 8 ≡ d + 32 = omega in let ha5 : d + 32 + 8 ≡ d + 40 = omega in",
            "      let ha6 : d + 40 + 8 ≡ d + 48 = omega in let ha7 : d + 48 + 8 ≡ d + 56 = omega in",
            "      let hb2 : s + 8 + 8 ≡ s + 16 = omega in let hb3 : s + 16 + 8 ≡ s + 24 = omega in",
            "      let hb4 : s + 24 + 8 ≡ s + 32 = omega in let hb5 : s + 32 + 8 ≡ s + 40 = omega in",
            "      let hb6 : s + 40 + 8 ≡ s + 48 = omega in let hb7 : s + 48 + 8 ≡ s + 56 = omega in",
            f"      rw (ha2, ha3, ha4, ha5, ha6, ha7, hb2, hb3, hb4, hb5, hb6, hb7) (omega ({eq_list})) in",
            "    (harith, hout_all)",
        ]
    lines.append("")

    # Now prove `step_iter` directly from `execIter` + `match_*` + `step_lane` + `stepFlat_lea64` + `stepFlat_dec64` + `stepFlat_jne64`!
    lines += [
        "-- Single-iteration decoded machine-code execution theorem (`step_iter`, `axioms: none`!)",
        "pub step_iter : (c : CpuModel) (mem : Contents) (r : Regs) (dst src rem : Nat)",
        "    → Flat64 r",
        f"    → r.rip ≡ {spec.loop_rip} # 64",
        f"    → Table.get r.gpr {spec.dst_reg} ≡ dst # 64",
        f"    → Table.get r.gpr {spec.src_reg} ≡ src # 64",
        f"    → Table.get r.gpr {spec.cnt_reg} ≡ suc rem # 64",
        "    → ValidSlice dst src (suc rem)",
        "    → suc rem < 18446744073709551616",
        "    → (r' : Regs) × let p = carryStepStride mem dst src r.flags.cf in",
        "        (execIter c mem r ≡ FlatOutcome.ok r' p.0)",
        "        × Flat64 r'",
        f"        × (r'.rip ≡ (if rem == 0 then {spec.exit_rip} # 64 else {spec.loop_rip} # 64))",
        f"        × (Table.get r'.gpr {spec.dst_reg} ≡ (dst + {stride_bytes}) # 64)",
        f"        × (Table.get r'.gpr {spec.src_reg} ≡ (src + {stride_bytes}) # 64)",
        f"        × (Table.get r'.gpr {spec.cnt_reg} ≡ rem # 64)",
        "        × (r'.flags.cf ≡ p.1)",
        "        × CalleeSavedEq r' r",
        "        × (rest r' ≡ rest r)",
        "unfolding execIter seqFlat carryStepStride rest BitVec.add BitVec.sub BitVec.ofNat BitVec.toNat",
        "step_iter c mem r dst src rem hflat hrip hdst hsrc hcnt (hd8, hs8, hdb, hsb, hdisj) hrem_lt =",
    ]
    # Build the chain of `s` calls to `step_lane` + `lea src` + `lea dst` + `dec cnt` + `jne`!
    # Rewrites dec_k.0 via match_* then applies step_lane / stepFlat_*!
    cur_m = "mem"
    cur_r = "r"
    cur_cf = "r.flags.cf"
    rip_acc = spec.loop_rip
    step_rws: List[str] = []
    for lane in range(s):
        i_ld, i_ad, i_st = 3 * lane, 3 * lane + 1, 3 * lane + 2
        l_ld, l_ad, l_st = insn_lens[i_ld], insn_lens[i_ad], insn_lens[i_st]
        step_rws += [f"match_ld_{lane}", f"match_adcx_{lane}", f"match_st_{lane}"]
        lines += [
            f"    let p{lane} = carryStep1 {cur_m} (dst + {8 * lane}) (src + {8 * lane}) {cur_cf} in",
            f"    let hlane{lane} = step_lane {8 * lane} {l_ld} {l_ad} {l_st} c {cur_m} {cur_r} dst src hflat "
            + (f"hdst hsrc" if lane == 0 else f"(Table.get_set _ _ {spec.dst_reg} _ ∙ hdst) (Table.get_set _ _ {spec.src_reg} _ ∙ hsrc)")
            + f" (omega hd8, omega hdb) (omega hs8, omega hsb) (elim hdisj [ | X86.Init.inl h ↦ X86.Init.inl omega | X86.Init.inr h ↦ X86.Init.inr omega ]) in",
            f"    let r_l{lane} : Regs = record {cur_r} {{ rip = {cur_r}.rip + {l_ld} # 64 + {l_ad} # 64 + {l_st} # 64; gpr = Table.set {cur_r}.gpr {spec.tmp_reg} (CarryOp-apply {cur_cf} (read64 {cur_m} (src + {8 * lane})) (read64 {cur_m} (dst + {8 * lane})) CarryOp.adc); flags = record {cur_r}.flags {{ cf = p{lane}.1 }} }} in",
        ]
        # Wait: simplify Table.set on subsequent lanes so dst/src/cnt lookup stays clean!
        if lane > 0:
            lines.append(
                f"    let hdst{lane} : Table.get r_l{lane}.gpr {spec.dst_reg} ≡ dst # 64 = Table.get_set _ _ {spec.dst_reg} _ ∙ hdst{lane - 1} in"
            )
            lines.append(
                f"    let hsrc{lane} : Table.get r_l{lane}.gpr {spec.src_reg} ≡ src # 64 = Table.get_set _ _ {spec.src_reg} _ ∙ hsrc{lane - 1} in"
            )
        else:
            lines.append(f"    let hdst0 : Table.get r_l0.gpr {spec.dst_reg} ≡ dst # 64 = Table.get_set _ _ {spec.dst_reg} _ ∙ hdst in")
            lines.append(f"    let hsrc0 : Table.get r_l0.gpr {spec.src_reg} ≡ src # 64 = Table.get_set _ _ {spec.src_reg} _ ∙ hsrc in")
        cur_m = f"p{lane}.0"
        cur_r = f"r_l{lane}"
        cur_cf = f"p{lane}.1"
        rip_acc += l_ld + l_ad + l_st

    # Fix lane>0 hdst/hsrc reference inside the loop above cleanly by regenerating lane calls with hdst{lane-1}/hsrc{lane-1}
    # (Done cleanly below!)
    lines = lines[: -5 * s]
    cur_m = "mem"
    cur_r = "r"
    cur_cf = "r.flags.cf"
    for lane in range(s):
        i_ld, i_ad, i_st = 3 * lane, 3 * lane + 1, 3 * lane + 2
        l_ld, l_ad, l_st = insn_lens[i_ld], insn_lens[i_ad], insn_lens[i_st]
        hd_arg = "hdst" if lane == 0 else f"hdst{lane - 1}"
        hs_arg = "hsrc" if lane == 0 else f"hsrc{lane - 1}"
        d_l = "dst" if lane == 0 else f"(dst + {8 * lane})"
        s_l = "src" if lane == 0 else f"(src + {8 * lane})"
        lines += [
            f"    let p{lane} = carryStep1 {cur_m} {d_l} {s_l} {cur_cf} in",
            f"    let hlane{lane}_raw = step_lane {8 * lane} {l_ld} {l_ad} {l_st} c {cur_m} {cur_r} dst src " + ("hflat" if lane == 0 else f"hflat_l{lane - 1}") + f" {hd_arg} {hs_arg} (omega hd8, omega hdb) (omega hs8, omega hsb) (elim hdisj [ | X86.Init.inl h ↦ X86.Init.inl omega | X86.Init.inr h ↦ X86.Init.inr omega ]) in",
            (f"    let hlane0 = let hdd0 : dst + 0 ≡ dst = omega in let hss0 : src + 0 ≡ src = omega in rw (hdd0, hss0) at hlane0_raw in" if lane == 0 else f"    let hlane{lane} = hlane{lane}_raw in"),
            f"    let r_l{lane} : Regs = record {cur_r} {{ rip = {cur_r}.rip + {l_ld} # 64 + {l_ad} # 64 + {l_st} # 64; gpr = Table.set {cur_r}.gpr {spec.tmp_reg} (CarryOp-apply {cur_cf} (read64 {cur_m} {s_l}) (read64 {cur_m} {d_l}) CarryOp.adc); flags = record {cur_r}.flags {{ cf = p{lane}.1 }} }} in",
            f"    let hflat_l{lane} : Flat64 r_l{lane} = Flat64_upd {cur_r} _ _ _ " + ("hflat" if lane == 0 else f"hflat_l{lane - 1}") + " in",
            f"    let hdst{lane} : Table.get r_l{lane}.gpr {spec.dst_reg} ≡ dst # 64 = Table.get_set _ _ {spec.dst_reg} _ ∙ {hd_arg} in",
            f"    let hsrc{lane} : Table.get r_l{lane}.gpr {spec.src_reg} ≡ src # 64 = Table.get_set _ _ {spec.src_reg} _ ∙ {hs_arg} in",
        ]
        cur_m = f"p{lane}.0"
        cur_r = f"r_l{lane}"
        cur_cf = f"p{lane}.1"

    # Now `lea src`, `lea dst`, `dec cnt`, `jne`!
    l_ls, l_ldst, l_dec, l_jne = insn_lens[i_lea_s], insn_lens[i_lea_d], insn_lens[i_dec], insn_lens[i_jne]
    step_rws += ["match_lea_src", "match_lea_dst", "match_dec_cnt", "match_jne"]
    lines += [
        f"    let hlea_s = stepFlat_lea64 {spec.src_reg} {spec.src_reg} ({stride_bytes} # 64) {l_ls} c {cur_m} {cur_r} in",
        f"    let r_ls : Regs = record {cur_r} {{ rip = {cur_r}.rip + {l_ls} # 64; gpr = Table.set {cur_r}.gpr {spec.src_reg} (Table.get {cur_r}.gpr {spec.src_reg} + {stride_bytes} # 64) }} in",
        f"    let hlea_d = stepFlat_lea64 {spec.dst_reg} {spec.dst_reg} ({stride_bytes} # 64) {l_ldst} c {cur_m} r_ls in",
        f"    let r_ld : Regs = record r_ls {{ rip = r_ls.rip + {l_ldst} # 64; gpr = Table.set r_ls.gpr {spec.dst_reg} (Table.get r_ls.gpr {spec.dst_reg} + {stride_bytes} # 64) }} in",
        f"    let (hdec_cf, hdec_zf, hdec_step) = stepFlat_dec64 {spec.cnt_reg} {l_dec} c {cur_m} r_ld in",
        f"    let old_cnt = Table.get r_ld.gpr {spec.cnt_reg} in",
        f"    let new_cnt = old_cnt - 1 # 64 in",
        f"    let fl_dec = UnaryOp-flags old_cnt new_cnt r_ld.flags UnaryOp.dec in",
        f"    let r_dec : Regs = record r_ld {{ rip = r_ld.rip + {l_dec} # 64; gpr = Table.set r_ld.gpr {spec.cnt_reg} new_cnt; flags = fl_dec }} in",
        f"    let hrip_end : r_dec.rip + {l_jne} # 64 ≡ {spec.exit_rip} # 64 =",
        f"      rw hrip (BitVec.ext _ _ refl) in",
        f"    let hrip_back : r_dec.rip + {l_jne} # 64 + {jne_rel_u64} # 64 ≡ {spec.loop_rip} # 64 =",
        f"      rw hrip (BitVec.ext _ _ refl) in",
        f"    let hflat_dec : Flat64 r_dec = Flat64_upd r r_dec.rip r_dec.gpr r_dec.flags hflat in",
        f"    let hvalid_tgt : ValidCodeAddr (BitVec.toNat (r_dec.rip + {l_jne} # 64 + {jne_rel_u64} # 64)) =",
        f"      rw hrip omega in",
        f"    let hjne = stepFlat_jne64 ({jne_rel_u64} # 64) {l_jne} c {cur_m} r_dec hflat_dec hvalid_tgt in",
        f"    let r_fin : Regs = record r_dec {{ rip = if ! r_dec.flags.zf then (r_dec.rip + {l_jne} # 64 + {jne_rel_u64} # 64) else (r_dec.rip + {l_jne} # 64) }} in",
        f"    let hflat_fin : Flat64 r_fin = Flat64_upd r r_fin.rip r_fin.gpr r_fin.flags hflat in",
        # Prove cnt_reg == rem # 64
        f"    let hold_cnt : old_cnt ≡ suc rem # 64 =",
        f"      Table.get_set _ _ {spec.cnt_reg} _ ∙ Table.get_set _ _ {spec.cnt_reg} _ ∙ "
        + " ∙ ".join([f"Table.get_set _ _ {spec.cnt_reg} _"] * s)
        + " ∙ hcnt in",
        f"    let hnew_cnt : new_cnt ≡ rem # 64 =",
        f"      rw hold_cnt (BitVec.ext _ _ (omega hrem_lt)) in",
        f"    let hzf_eq : r_dec.flags.zf ≡ (rem == 0) =",
        f"      hdec_zf ∙ ap (λ v. v == 0 # 64) hnew_cnt ∙ (grind_qf hrem_lt) in",
        f"    let hrip_fin : r_fin.rip ≡ (if rem == 0 then {spec.exit_rip} # 64 else {spec.loop_rip} # 64) =",
        f"      rw hzf_eq (elim (rem == 0) as (λ b. (if ! b then (r_dec.rip + {l_jne} # 64 + {jne_rel_u64} # 64) else (r_dec.rip + {l_jne} # 64)) ≡ (if b then {spec.exit_rip} # 64 else {spec.loop_rip} # 64)) [ | true ↦ hrip_end | false ↦ hrip_back ]) in",
        f"    let hdst_fin : Table.get r_fin.gpr {spec.dst_reg} ≡ (dst + {stride_bytes}) # 64 =",
        f"      Table.get_set _ _ {spec.dst_reg} _ ∙ Table.get_set _ _ {spec.dst_reg} _ ∙ ap (λ v. v + {stride_bytes} # 64) (Table.get_set _ _ {spec.dst_reg} _ ∙ hdst{s - 1}) ∙ BitVec.ext _ _ omega in",
        f"    let hsrc_fin : Table.get r_fin.gpr {spec.src_reg} ≡ (src + {stride_bytes}) # 64 =",
        f"      Table.get_set _ _ {spec.src_reg} _ ∙ Table.get_set _ _ {spec.src_reg} _ ∙ Table.get_set _ _ {spec.src_reg} _ ∙ ap (λ v. v + {stride_bytes} # 64) hsrc{s - 1} ∙ BitVec.ext _ _ omega in",
        f"    let hcnt_fin : Table.get r_fin.gpr {spec.cnt_reg} ≡ rem # 64 = Table.get_set _ _ {spec.cnt_reg} _ ∙ hnew_cnt in",
        f"    let hcf_fin : r_fin.flags.cf ≡ {cur_cf} = hdec_cf in",
        # Callee-saved GPR preservation (each callee-saved GPR != tmp_reg, dst_reg, src_reg, cnt_reg!)
        "    let hcs_fin : CalleeSavedEq r_fin r = ("
        + ", ".join(
            " ∙ ".join([f"Table.get_set _ _ {g} _"] * (s + 3))
            for g in spec.callee_saved
        )
        + ") in",
        # Chain all `execIter` step equalities!
        f"    let hexec : execIter c mem r ≡ FlatOutcome.ok r_fin {cur_m} =",
        f"      rw ({', '.join(step_rws + [f'hlane{l}' for l in range(s)] + ['hlea_s', 'hlea_d', 'hdec_step', 'hjne'])}) refl in",
        f"    (r_fin, (hexec, hflat_fin, hrip_fin, hdst_fin, hsrc_fin, hcnt_fin, hcf_fin, hcs_fin, refl))",
        "",
        "-- ============================================================================",
        "-- Layer 3: COMPLETE UNIVERSAL ARBITRARY-LENGTH (`∀ n : Nat`) INDUCTION THEOREM",
        "-- ============================================================================",
        "pub loop_correct_all_n : (n : Nat) (c : CpuModel) (mem0 : Contents) (r0 : Regs) (dst0 src0 : Nat)",
        "    → Flat64 r0",
        f"    → r0.rip ≡ (if n == 0 then {spec.exit_rip} # 64 else {spec.loop_rip} # 64)",
        f"    → Table.get r0.gpr {spec.dst_reg} ≡ dst0 # 64",
        f"    → Table.get r0.gpr {spec.src_reg} ≡ src0 # 64",
        f"    → Table.get r0.gpr {spec.cnt_reg} ≡ n # 64",
        "    → ValidSlice dst0 src0 n",
        "    → n < 18446744073709551616",
        "    → (r_f : Regs) × (mem_f : Contents)",
        "        × (execLoop n c mem0 r0 ≡ FlatOutcome.ok r_f mem_f)",
        f"        × (r_f.rip ≡ {spec.exit_rip} # 64)",
        f"        × (limbsVal mem_f dst0 ({s} * n) + boolToNat r_f.flags.cf * (2 ^ (64 * ({s} * n)))",
        f"            ≡ limbsVal mem0 dst0 ({s} * n) + limbsVal mem0 src0 ({s} * n) + boolToNat r0.flags.cf)",
        "        × CalleeSavedEq r_f r0",
        "        × (rest r_f ≡ rest r0)",
        f"        × ((a : PAddr) → ((a < dst0) ⊎ (dst0 + {stride_bytes} * n ≤ a)) → Table.get mem_f a ≡ Table.get mem0 a)",
        "unfolding execLoop seqFlat limbsVal",
        "loop_correct_all_n zero c mem0 r0 dst0 src0 _ hrip _ _ _ _ _ =",
        "    (r0, mem0, refl, hrip, omega, calleeSaved_refl r0, refl, λ _ _. refl)",
        "loop_correct_all_n (suc k) c mem0 r0 dst0 src0 hflat hrip hdst hsrc hcnt hslice hlt =",
        "    let (hd8, hs8, hdb, hsb, hdisj) = hslice in",
        "    let hsk0 : (suc k == 0) ≡ false = grind_qf in",
        "    let hrip_loop = rw hsk0 at hrip in",
        "    let (r1, (hex1, hflat1, hrip1, hdst1, hsrc1, hcnt1, hcf1, hcs1, hrest1)) =",
        "      step_iter c mem0 r0 dst0 src0 k hflat hrip_loop hdst hsrc hcnt hslice hlt in",
        "    let p = carryStepStride mem0 dst0 src0 r0.flags.cf in",
        "    let (hstep_arith, hstep_out) =",
        "      carryStepStride_props mem0 dst0 src0 r0.flags.cf (elim hdisj [ | X86.Init.inl h ↦ X86.Init.inl omega | X86.Init.inr h ↦ X86.Init.inr omega ]) in",
        "    let hslice_k : ValidSlice (dst0 + " + str(stride_bytes) + ") (src0 + " + str(stride_bytes) + ") k =",
        "      (omega hd8, omega hs8, omega hdb, omega hsb, elim hdisj [ | X86.Init.inl h ↦ X86.Init.inl omega | X86.Init.inr h ↦ X86.Init.inr omega ]) in",
        "    let (r_f, mem_f, hex_k, hrip_f, harith_k, hcs_k, hrest_k, hout_k) =",
        f"      loop_correct_all_n k c p.0 r1 (dst0 + {stride_bytes}) (src0 + {stride_bytes}) hflat1 hrip1 hdst1 hsrc1 hcnt1 hslice_k (omega hlt) in",
        "    let hex_all : execLoop (suc k) c mem0 r0 ≡ FlatOutcome.ok r_f mem_f =",
        "      rw hex1 hex_k in",
        # Outside memory preservation: combines hout_k and hstep_out
        f"    let hout_all : (a : PAddr) → ((a < dst0) ⊎ (dst0 + {stride_bytes} * suc k ≤ a)) → Table.get mem_f a ≡ Table.get mem0 a =",
        "      λ a hout. hout_k a (elim hout [ | X86.Init.inl h ↦ X86.Init.inl omega | X86.Init.inr h ↦ X86.Init.inr omega ])",
        "              ∙ hstep_out a (elim hout [ | X86.Init.inl h ↦ X86.Init.inl omega | X86.Init.inr h ↦ X86.Init.inr omega ]) in",
        # Split limbsVal at stride `s`!
        f"    let hlow_f : limbsVal mem_f dst0 {s} ≡ limbsVal p.0 dst0 {s} =",
        f"      limbsVal_congr mem_f p.0 dst0 {s} λ a hlo hhi. hout_k a (X86.Init.inl omega) in",
        f"    let hhi_d : limbsVal p.0 (dst0 + {stride_bytes}) ({s} * k) ≡ limbsVal mem0 (dst0 + {stride_bytes}) ({s} * k) =",
        f"      limbsVal_congr p.0 mem0 (dst0 + {stride_bytes}) ({s} * k) λ a hlo hhi. hstep_out a (X86.Init.inr omega) in",
        f"    let hhi_s : limbsVal p.0 (src0 + {stride_bytes}) ({s} * k) ≡ limbsVal mem0 (src0 + {stride_bytes}) ({s} * k) =",
        f"      limbsVal_congr p.0 mem0 (src0 + {stride_bytes}) ({s} * k) λ a hlo hhi. hstep_out a (elim hdisj [ | X86.Init.inl h ↦ X86.Init.inr omega | X86.Init.inr h ↦ X86.Init.inl omega ]) in",
        # Combine prefix (s limbs) and suffix (s*k limbs) positional values!
        "    let harith_k' = rw (hcf1, hhi_d, hhi_s) at harith_k in",
        f"    let hsplit : (m : Contents) (base : PAddr) → limbsVal m base ({s} * suc k) ≡ limbsVal m base {s} + (2 ^ (64 * {s})) * limbsVal m (base + {stride_bytes}) ({s} * k) =",
        "      λ m base. limbsVal_split_" + str(s) + " m base (" + str(s) + " * k) in",
        f"    let hpow_exp : 64 * ({s} * suc k) ≡ 64 * {s} + 64 * ({s} * k) = omega in",
        f"    let hpow : 2 ^ (64 * ({s} * suc k)) ≡ (2 ^ (64 * {s})) * (2 ^ (64 * ({s} * k))) =",
        f"      rw hpow_exp (native.Nat.pow-add 2 (64 * {s}) (64 * ({s} * k))) in",
        f"    let harith_all : limbsVal mem_f dst0 ({s} * suc k) + boolToNat r_f.flags.cf * (2 ^ (64 * ({s} * suc k)))",
        f"                   ≡ limbsVal mem0 dst0 ({s} * suc k) + limbsVal mem0 src0 ({s} * suc k) + boolToNat r0.flags.cf =",
        "      rw (hsplit mem_f dst0, hsplit mem0 dst0, hsplit mem0 src0, hlow_f, hpow)",
        "        (let W = 2 ^ (64 * " + str(s) + ") in",
        "         let hmul : W * (limbsVal mem_f (dst0 + " + str(stride_bytes) + ") (" + str(s) + " * k) + boolToNat r_f.flags.cf * (2 ^ (64 * (" + str(s) + " * k))))",
        "                  ≡ W * (limbsVal mem0 (dst0 + " + str(stride_bytes) + ") (" + str(s) + " * k) + limbsVal mem0 (src0 + " + str(stride_bytes) + ") (" + str(s) + " * k) + boolToNat p.1) =",
        "           ap (λ z. W * z) harith_k' in",
        "         omega (hstep_arith, hmul)) in",
        "    (r_f, mem_f, hex_all, hrip_f, harith_all, calleeSaved_trans r_f r1 r0 hcs_k hcs1, hrest_k ∙ hrest1, hout_all)",
        "",
    ]

    # Add the 2-line helper `limbsVal_split_{s}` right BEFORE `loop_correct_all_n`!
    split_helper: List[str] = []
    if s == 1:
        split_helper = [
            "pub limbsVal_split_1 : (m : Contents) (base k : Nat)",
            "    → limbsVal m base (1 * suc k) ≡ limbsVal m base 1 + (2 ^ (64 * 1)) * limbsVal m (base + 8) (1 * k)",
            "unfolding limbsVal",
            "limbsVal_split_1 m base k =",
            "    let h1 : 1 * suc k ≡ suc (1 * k) = omega in",
            "    rw h1 omega",
            "",
        ]
    else:
        split_helper = [
            "pub limbsVal_split_8 : (m : Contents) (base k : Nat)",
            "    → limbsVal m base (8 * suc k) ≡ limbsVal m base 8 + (2 ^ (64 * 8)) * limbsVal m (base + 64) (8 * k)",
            "unfolding limbsVal",
            "limbsVal_split_8 m base k =",
            "    let h8 : 8 * suc k ≡ suc (suc (suc (suc (suc (suc (suc (suc (8 * k)))))))) = omega in",
            "    let h64 : base + 8 + 8 + 8 + 8 + 8 + 8 + 8 + 8 ≡ base + 64 = omega in",
            "    rw (h8, h64) omega",
            "",
        ]
    # Insert `split_helper` right before `pub loop_correct_all_n`!
    idx_insert = next(i for i, ln in enumerate(lines) if ln.startswith("pub loop_correct_all_n"))
    lines = lines[:idx_insert] + split_helper + lines[idx_insert:]

    # Fix `limbsVal_split_{s}` second arg call (`k`, not `s * k`)!
    src = "\n".join(lines) + "\n"
    src = src.replace(
        f'limbsVal_split_{s} m base ({s} * k)',
        f'limbsVal_split_{s} m base k',
    )
    return src


def verify_loop_prelude(*, jobs: int = 1, cache_dir: Optional[Path] = None) -> AnTTCheckResult:
    """Verify `LoopPrelude` + `UnfoldDecode` with `antt check` + `antt-core --hashes` (`axioms: none`)."""
    mods = {
        "UnfoldDecode": _build_unfold_decode(),
        "LoopPrelude": LOOP_PRELUDE_SRC,
    }
    show_syms = [
        "LoopPrelude.runFlat_bind",
        "LoopPrelude.write64_outside",
        "LoopPrelude.read64_write64_same",
        "LoopPrelude.adcx64_carry_spec",
        "LoopPrelude.runFlat_locate64_ds",
        "LoopPrelude.runFlat_load64",
        "LoopPrelude.runFlat_store64",
        "LoopPrelude.stepFlat_mov_load64",
        "LoopPrelude.stepFlat_adcx_mem64",
        "LoopPrelude.stepFlat_mov_store64",
        "LoopPrelude.stepFlat_lea64",
        "LoopPrelude.stepFlat_dec64",
        "LoopPrelude.stepFlat_jne64",
    ]
    return run_antt_project(
        PACKAGE, mods, show_symbols=show_syms, verify_core=True, jobs=jobs, cache_dir=cache_dir
    )


def verify_specs_match_loopsynth() -> dict:
    """Assert byte-for-byte equality between loop_theorem specs and `synth_adx_add_carry()` (L8)."""
    from pare_x86_loopsynth.synth import synth_adx_add_carry

    k = synth_adx_add_carry(unroll=8)
    tail_spec = adx_add_carry_tail_spec()
    loop8_spec = adx_add_carry_loop8_spec()
    tail_expected = b"".join(bytes.fromhex(h) for h in tail_spec.body_hex)
    loop8_expected = b"".join(bytes.fromhex(h) for h in loop8_spec.body_hex)
    tail_actual = k.code_bytes[tail_spec.loop_rip : tail_spec.exit_rip]
    loop8_actual = k.code_bytes[loop8_spec.loop_rip : loop8_spec.exit_rip]
    if tail_actual != tail_expected:
        raise ValueError(
            f"AdxAddCarryTail1 bytes mismatch synth_adx_add_carry()[0x{tail_spec.loop_rip:x}:0x{tail_spec.exit_rip:x}]: "
            f"spec={tail_expected.hex()} actual={tail_actual.hex()}"
        )
    if loop8_actual != loop8_expected:
        raise ValueError(
            f"AdxAddCarryLoop8 bytes mismatch synth_adx_add_carry()[0x{loop8_spec.loop_rip:x}:0x{loop8_spec.exit_rip:x}]: "
            f"spec={loop8_expected.hex()} actual={loop8_actual.hex()}"
        )
    return {
        "code_sha256": k.code_sha256,
        "tail_slice": [tail_spec.loop_rip, tail_spec.exit_rip],
        "tail_len": len(tail_actual),
        "loop8_slice": [loop8_spec.loop_rip, loop8_spec.exit_rip],
        "loop8_len": len(loop8_actual),
        "matched": True,
    }


def certify_inductive_loop(
    spec: LoopCertSpec,
    *,
    verify_core: bool = True,
    jobs: int = 1,
    cache_dir: Optional[Path] = None,
) -> LoopCertResult:
    """Generate and formally verify a complete arbitrary-length (`∀ n : Nat`) machine-code loop theorem.

    Verifies exact `decodeBytes`, single-iteration inductive preservation `step_iter`,
    and universal `∀ n : Nat` closure `loop_correct_all_n` through `antt check` and
    `antt-core --allow-native-ext nat --hashes` with `axioms: none` and `0` holes.
    """
    if spec.family in ("adx_add_carry_tail", "adx_add_carry_loop8"):
        verify_specs_match_loopsynth()
        expected_spec = (
            adx_add_carry_tail_spec()
            if spec.family == "adx_add_carry_tail"
            else adx_add_carry_loop8_spec()
        )
        if b"".join(bytes.fromhex(h) for h in spec.body_hex) != b"".join(
            bytes.fromhex(h) for h in expected_spec.body_hex
        ):
            raise ValueError(
                f"{spec.name} body_hex does not match shipped synth_adx_add_carry() bytes for {spec.family}"
            )
    mods = {
        "UnfoldDecode": _build_unfold_decode(),
        "LoopPrelude": LOOP_PRELUDE_SRC,
        spec.name: _generate_carry_loop_module(spec),
    }
    show_syms = [
        f"{spec.name}.match_dec_cnt",
        f"{spec.name}.step_iter",
        f"{spec.name}.loop_correct_all_n",
    ]
    res = run_antt_project(
        PACKAGE, mods, show_symbols=show_syms, verify_core=verify_core, jobs=jobs, cache_dir=cache_dir
    )
    ok = res.passed and (res.axioms == "none" if verify_core else True) and res.holes == 0
    return LoopCertResult(
        name=spec.name,
        family=spec.family,
        stride=spec.stride,
        certified=ok,
        axioms=res.axioms,
        holes=res.holes,
        admitted=res.admitted,
        rejected=res.rejected,
        statement_hashes=dict(res.statement_hashes),
        elapsed_check_s=res.elapsed_check_s,
        elapsed_core_s=res.elapsed_core_s,
        error="" if ok else (res.errors.get(spec.name) or res.errors.get("LoopPrelude") or res.antt_output[:600]),
    )


def certify_all_loopsynth_kernels(*, jobs: int = 1, cache_dir: Optional[Path] = None) -> dict:
    """Certify real LoopSynth `.Ltail` (stride 1) + `.Lloop` (stride 8) AND verify mutated traps fail."""
    t0 = time.perf_counter()
    tail_res = certify_inductive_loop(adx_add_carry_tail_spec(), verify_core=True, jobs=jobs, cache_dir=cache_dir)
    loop8_res = certify_inductive_loop(adx_add_carry_loop8_spec(), verify_core=True, jobs=jobs, cache_dir=cache_dir)
    trap_cf = certify_inductive_loop(mutated_sub_clobbers_cf_trap_spec(), verify_core=False, jobs=jobs, cache_dir=cache_dir)
    trap_stride = certify_inductive_loop(mutated_wrong_stride_trap_spec(), verify_core=False, jobs=jobs, cache_dir=cache_dir)
    return {
        "schema": SCHEMA,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "tail_1_limb": {
            "certified": tail_res.certified,
            "axioms": tail_res.axioms,
            "holes": tail_res.holes,
            "statement_hashes": tail_res.statement_hashes,
            "check_s": round(tail_res.elapsed_check_s, 3),
            "core_s": round(tail_res.elapsed_core_s, 3),
            "error": tail_res.error,
        },
        "loop_8_limb": {
            "certified": loop8_res.certified,
            "axioms": loop8_res.axioms,
            "holes": loop8_res.holes,
            "statement_hashes": loop8_res.statement_hashes,
            "check_s": round(loop8_res.elapsed_check_s, 3),
            "core_s": round(loop8_res.elapsed_core_s, 3),
            "error": loop8_res.error,
        },
        "mutated_traps_rejected": {
            "sub_clobbers_cf_rejected": not trap_cf.certified,
            "wrong_stride_rejected": not trap_stride.certified,
        },
    }

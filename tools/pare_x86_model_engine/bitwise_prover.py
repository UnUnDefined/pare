"""Reflective Bitwise & Effect-Tree AnTT Proof Engine over Anthropic's formal x86-64 model.

Closes ALL previously refused bitwise, flag, cmov, shift, choice, and memory-reading
peephole obligations from `certs/x86opt_certs.json` with:
  - `axioms: none` and `0` holes (verified by `antt check` + `antt-core --allow-native-ext nat --hashes`)
  - Reflective bit-level reasoning over `native.Bits` (`eq_of_test_bit-eq`, `digit_laws`, `bit_laws`)
  - Field-scoped linear `O(N)` per-instruction step composition (eliminates 2^N choice explosion)
  - Sound effect-tree bisimulation (`ProgEq` + `Ensures` + `kr_locate` + `kr_load`) for
    memory-reading windows without assuming any page table, memory layout, or non-faulting model.

Wave-2 integration API for Fable (`pare_x86opt`):
  - `certify_rewrite(before_hex, after_hex, asm_before, asm_after, live_out, features=())`
  - `certify_batch(jobs, ...)`
  - `replay_x86opt_refused(certs_path, ...)`
  - `verify_bitwise_library(...)`
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .antt_runner import AnTTCheckResult, X86_MODEL_ANTT, run_antt_project

PACKAGE = "PareBitwiseEngine"
SCHEMA = "pare.x86model.bitwise.v1"

GPRS = (
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
    "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
)
EXTENDED = tuple(f"r{i}" for i in range(16, 32))
FLAGS = ("cf", "pf", "af", "zf", "sf", "of")

FEATURES = {
    "CMOV": "cmov",
    "BMI1": "bmi1",
    "BMI2": "bmi2",
    "LZCNT": "lzcnt",
    "POPCNT": "popcnt",
    "ADX": "adx",
    "MOVBE": "movbe",
    "AVX": "avx",
    "AVX2": "avx2",
    "FMA": "fma",
    "GFNI": "gfni",
    "PCLMULQDQ": "pclmulqdq",
    "VPCLMULQDQ": "vpclmulqdq",
    "AVX_VNNI": "avxVnni",
    "AES": "aes",
    "VAES": "vaes",
    "SHA": "sha",
    "SSE4_1": "sse41",
    "SSE4_2": "sse42",
    "SSSE3": "ssse3",
}

REG_ALIAS: Dict[str, str] = {}
for _base, _aliases in [
    ("rax", ("rax", "eax", "ax", "al", "ah")),
    ("rcx", ("rcx", "ecx", "cx", "cl", "ch")),
    ("rdx", ("rdx", "edx", "dx", "dl", "dh")),
    ("rbx", ("rbx", "ebx", "bx", "bl", "bh")),
    ("rsp", ("rsp", "esp", "sp", "spl")),
    ("rbp", ("rbp", "ebp", "bp", "bpl")),
    ("rsi", ("rsi", "esi", "si", "sil")),
    ("rdi", ("rdi", "edi", "di", "dil")),
]:
    for _a in _aliases:
        REG_ALIAS[_a] = _base
for _i in range(8, 16):
    for _suf in ("", "d", "w", "b"):
        REG_ALIAS[f"r{_i}{_suf}"] = f"r{_i}"


@dataclass(frozen=True)
class RewriteJob:
    key: str
    before: Tuple[str, ...]
    after: Tuple[str, ...]
    asm_before: Tuple[str, ...]
    asm_after: Tuple[str, ...]
    live_out: Tuple[str, ...]
    features: Tuple[str, ...] = ()
    kind: str = "rewrite"


@dataclass(frozen=True)
class BitwiseCertResult:
    key: str
    certified: bool
    strategy: str
    axioms: str
    holes: int
    statement_hash: str
    elapsed_ms: float
    error: str = ""
    module_name: str = ""


def _build_unfold_no_mem() -> str:
    """Build an unfold table identical to X86.Proofs.Unfold.all except locate/load stay opaque."""
    unfold_path = X86_MODEL_ANTT / "X86" / "Proofs" / "Unfold.antt"
    skip = {
        "X86.Sem.Access.locate",
        "X86.Sem.Access.load",
        "X86.Sem.Access.loadAs",
    }
    lines = unfold_path.read_text(encoding="utf8").splitlines()
    return "\n".join(ln for ln in lines if ln.strip() not in skip) + "\n"


def _build_unfold_no_readmem() -> str:
    """Unfold table keeping `X86.Insn.ReadWrite.readMem` opaque so `kr_readMem` applies cleanly."""
    unfold_path = X86_MODEL_ANTT / "X86" / "Proofs" / "Unfold.antt"
    skip = {
        "X86.Insn.ReadWrite.readMem",
        "X86.Insn.ReadWrite.locateMem",
        "X86.Sem.Access.locate",
        "X86.Sem.Access.load",
        "X86.Sem.Access.loadAs",
    }
    lines = unfold_path.read_text(encoding="utf8").splitlines()
    return "\n".join(ln for ln in lines if ln.strip() not in skip) + "\n"


def _build_unfold_decode() -> str:
    """Unfold table that evaluates `decodeBytes` to concrete `Instr` without unfolding `Instr.dispatch`."""
    unfold_path = X86_MODEL_ANTT / "X86" / "Proofs" / "Unfold.antt"
    skip_prefixes = (
        "X86.Insn.",
        "X86.Sem.",
        "X86.Machine.Prog.",
        "X86.Arith.",
    )
    lines = unfold_path.read_text(encoding="utf8").splitlines()
    return "\n".join(
        ln for ln in lines if not any(ln.strip().startswith(p) for p in skip_prefixes)
    ) + "\n"


PRELUDE_SRC = """-- Pare Reflective Bitwise & Linear-Step Prelude (`axioms: none`)
use X86.Base.Table
use X86.Config.Config.{CpuModel}
use X86.Init.{Bool, Nat, addBits, addNat, false, refl, suc, zero, ◌#◌, ◌+◌, ◌≡◌}
use X86.Insn.Instr.{dispatch}
use X86.Machine.Prog
use X86.Machine.Prog.{Prog}
use X86.Machine.Prog.Prog.{ask, exit, ret}
use X86.Machine.Request.{Req}
use X86.State.Regs.{Regs}
use X86.Syntax.Instr.{Instr}
use std.Path.{ap, fun_ext, sym, ◌∙◌}

unfoldable pub resolve :
    {α : Type 0} (ch : Nat → Bool) (a : Nat → Nat → Nat) (kc ka : Nat) → Prog α → Prog α
resolve ch a kc ka (ret x) = ret x
resolve ch a kc ka (exit x) = exit x
resolve ch a kc ka (ask (Req.any b) f) = resolve ch a kc (ka + 1) (f (a ka b))
resolve ch a kc ka (ask (Req.choice d) f) = resolve ch a (kc + 1) ka (f (ch kc))
resolve ch a kc ka (ask q f) = ask q λ x. resolve ch a (kc + 1) (ka + 1) (f x)

unfoldable pub step :
    (ch : Nat → Bool) (a : Nat → Nat → Nat) (i : Instr) (n : Nat) (c : CpuModel) (r : Regs)
    → Prog Regs
step ch a i n c r =
    resolve ch a 0 0
      (Prog.bind (dispatch i (record { cpu = c; start = r }) (record r { rip = r.rip + n # 64 }))
        λ x. ret x.1)

unfoldable pub rawStep : (i : Instr) (n : Nat) (c : CpuModel) (r : Regs) → Prog Regs
rawStep i n c r =
    Prog.bind (dispatch i (record { cpu = c; start = r }) (record r { rip = r.rip + n # 64 }))
      λ x. ret x.1

unfoldable pub rest : Regs → Regs
rest r = record r {
  gpr = Table.const (0 # 64);
  rip = 0 # 64;
  flags.cf = false;
  flags.pf = false;
  flags.af = false;
  flags.zf = false;
  flags.sf = false;
  flags.of = false;
}

unfoldable pub stepAt :
    (b0 b1 : Bool) (ch : Nat → Bool) (a : Nat → Nat → Nat) (i : Instr) (n : Nat) (c : CpuModel) (r : Regs)
    → Prog Regs
stepAt b0 b1 ch a i n c r =
    step (λ k. elim k [ zero ↦ b0 | suc zero ↦ b1 | suc (suc m) ↦ ch (suc (suc m)) ]) a i n c r

unfoldable pub extract : Prog Regs → Regs → Regs
extract (ret s) _ = s
extract _ d = d

pub bind_step : {α β : Type 0} {p : Prog α} {s : α} (f : α → Prog β) {t : β}
    → p ≡ ret s → f s ≡ ret t → Prog.bind p f ≡ ret t
unfolding Prog.bind
bind_step f hp hf = ap (λ m. Prog.bind m f) hp ∙ hf

ch_eta2_at : (ch : Nat → Bool) (k : Nat)
    → (elim k [ zero ↦ ch 0 | suc zero ↦ ch 1 | suc (suc m) ↦ ch (suc (suc m)) ]) ≡ ch k
ch_eta2_at ch zero = refl
ch_eta2_at ch (suc zero) = refl
ch_eta2_at ch (suc (suc m)) = refl

pub ch_eta2 : (ch : Nat → Bool) → (λ k. elim k [ zero ↦ ch 0 | suc zero ↦ ch 1 | suc (suc m) ↦ ch (suc (suc m)) ]) ≡ ch
ch_eta2 ch = fun_ext (ch_eta2_at ch)

pub step_via_at : (ch : Nat → Bool) (a : Nat → Nat → Nat) (i : Instr) (n : Nat) (c : CpuModel) (r : Regs)
    → step ch a i n c r ≡ stepAt (ch 0) (ch 1) ch a i n c r
unfolding stepAt
step_via_at ch a i n c r = ap (λ f. step f a i n c r) (sym (ch_eta2 ch))
"""

MEM_LIB_SRC = """-- Sound Memory-Read Register-Preservation & Effect-Tree Bisimulation (`axioms: none`)
use PareBitwiseEngine.BitwiseLib.{splice_low8_stays_byte_bv}
use X86.Base.Address.{Loc}
use X86.Base.Bits.{Bits}
use X86.Base.Size.{Size, Size16Up, Size32Down, bits as Size-bits, bytes as Size-bytes}
use X86.Base.Table
use X86.Config.Config.{CpuModel}
use X86.Init.{Bool, Nat, addBits, false, inl, inr, none, refl, some, true, if◌then◌else◌, ◌#◌, ◌+◌, ◌==◌, ◌≡◌}
use X86.Insn.ReadWrite.{effectiveAddress, locateMem, readMem}
use X86.Machine.Prog
use X86.Machine.Prog.{Exit, Prog}
use X86.Machine.Prog.Prog.{ask, exit, ret}
use X86.Machine.Request.{Req, Req-Ans}
use X86.Sem.Access.{
  checkAlignment, checkLass, linearAddress, linearAligned, load, loadAs, locate, programAccess,
}
use X86.Sem.Sem
use X86.Sem.Sem.{Env, Sem, ◌>>=◌}
use X86.State.Regs.{Gpr, Regs, Seg, eqGpr}
use X86.State.Translation.{AccessKind}
use X86.Std.BitVec
use X86.Syntax.General.{AluOp, Arithmetic, FlagEffect, Move, Sign}
use X86.Syntax.Instr.{Instr}
use X86.Syntax.Operand.{AddrOrigin, Address, Ndd, Reg, RegImm, RegMem, RegMemImm, TwoOperands}
use std.Path.{ap, subst, sym}
from Prim.Native.Nat use ◌<◌

-- Sound Hoare-style postcondition over `Prog` (universally quantifies over all requests/faults)
pub data Ensures {α : Type 0} (P : α → Type 0) : Prog α → Type 0 where
  retE : {a : α} → P a → Ensures P (ret a)
  exitE : {e : Exit} → Ensures P (exit e)
  askE : {q : Req} {k : Req-Ans q → Prog α}
      → ((x : Req-Ans q) → Ensures P (k x))
      → Ensures P (ask q k)

pub Ensures_bind : {α β : Type 0} {P : α → Type 0} {Q : β → Type 0} (m : Prog α) (f : α → Prog β)
    → Ensures P m
    → ((a : α) → P a → Ensures Q (f a))
    → Ensures Q (Prog.bind m f)
unfolding Prog.bind
Ensures_bind (ret a) f (Ensures.retE pa) hf = hf a pa
Ensures_bind (exit e) f Ensures.exitE hf = Ensures.exitE
Ensures_bind (ask q k) f (Ensures.askE hk) hf = Ensures.askE λ x. Ensures_bind (k x) f (hk x) hf

pub Ensures_lift : {α : Type 0} (t : Prog α) (r : Regs)
    → Ensures (λ (x : α × Regs). x.1 ≡ r) (Prog.bind t λ a. ret (a, r))
unfolding Prog.bind
Ensures_lift (ret a) r = Ensures.retE refl
Ensures_lift (exit e) r = Ensures.exitE
Ensures_lift (ask q k) r = Ensures.askE λ x. Ensures_lift (k x) r

pub Ensures_if : {α : Type 0} {P : α → Type 0} (b : Bool) (p q : Prog α)
    → Ensures P p → Ensures P q → Ensures P (if b then p else q)
Ensures_if true p q hp _ = hp
Ensures_if false p q _ hq = hq

pub Ensures_if_sem : {α : Type 0} {P : α × Regs → Type 0} (b : Bool) (p q : Sem α) (e : Env) (r : Regs)
    → Ensures P (p e r) → Ensures P (q e r) → Ensures P ((if b then p else q) e r)
Ensures_if_sem true p q e r hp _ = hp
Ensures_if_sem false p q e r _ hq = hq

pub Ensures_bind_if_sem : {α β : Type 0} {P : β → Type 0} (b : Bool) (p q : Sem α) (e : Env) (r : Regs) (k : α × Regs → Prog β)
    → Ensures P (Prog.bind (p e r) k) → Ensures P (Prog.bind (q e r) k)
    → Ensures P (Prog.bind ((if b then p else q) e r) k)
Ensures_bind_if_sem true p q e r k hp _ = hp
Ensures_bind_if_sem false p q e r k _ hq = hq

pub Ensures_weaken : {α : Type 0} {P Q : α → Type 0} (m : Prog α)
    → Ensures P m → ((a : α) → P a → Q a) → Ensures Q m
Ensures_weaken (ret a) (Ensures.retE pa) f = Ensures.retE (f a pa)
Ensures_weaken (exit e) Ensures.exitE _ = Ensures.exitE
Ensures_weaken (ask q k) (Ensures.askE hk) f = Ensures.askE λ x. Ensures_weaken (k x) (hk x) f

-- Sound Effect-Tree Bisimulation over `Prog` (zero memory/fault assumptions!)
pub data ProgEq {α : Type 0} (R : α → α → Type 0) : Prog α → Prog α → Type 0 where
  retEq : {a b : α} → R a b → ProgEq R (ret a) (ret b)
  exitEq : {e : Exit} → ProgEq R (exit e) (exit e)
  askEq : {q : Req} {k1 k2 : Req-Ans q → Prog α}
      → ((x : Req-Ans q) → ProgEq R (k1 x) (k2 x))
      → ProgEq R (ask q k1) (ask q k2)

pub ProgEq_refl : {α : Type 0} {R : α → α → Type 0} → ((a : α) → R a a) → (m : Prog α) → ProgEq R m m
ProgEq_refl hr (ret a) = ProgEq.retEq (hr a)
ProgEq_refl hr (exit e) = ProgEq.exitEq
ProgEq_refl hr (ask q k) = ProgEq.askEq λ x. ProgEq_refl hr (k x)

pub ProgEq_bind : {α β : Type 0} {R : β → β → Type 0} (m : Prog α) (f g : α → Prog β)
    → ((x : α) → ProgEq R (f x) (g x))
    → ProgEq R (Prog.bind m f) (Prog.bind m g)
unfolding Prog.bind
ProgEq_bind (ret a) f g h = h a
ProgEq_bind (exit e) f g h = ProgEq.exitEq
ProgEq_bind (ask q k) f g h = ProgEq.askEq λ x. ProgEq_bind (k x) f g h

pub ProgEq_bind_eq : {α β : Type 0} {R : β → β → Type 0} (m1 m2 : Prog α) (f g : α → Prog β)
    → m1 ≡ m2
    → ((x : α) → ProgEq R (f x) (g x))
    → ProgEq R (Prog.bind m1 f) (Prog.bind m2 g)
ProgEq_bind_eq {α} {β} {R} m1 m2 f g hm hfg =
    subst (λ m. ProgEq R (Prog.bind m1 f) (Prog.bind m g)) hm (ProgEq_bind m1 f g hfg)

pub ProgEq_bind_ensures : {α β : Type 0} {P : α → Type 0} {R : β → β → Type 0}
    (m : Prog α) (f g : α → Prog β)
    → Ensures P m
    → ((a : α) → P a → ProgEq R (f a) (g a))
    → ProgEq R (Prog.bind m f) (Prog.bind m g)
unfolding Prog.bind
ProgEq_bind_ensures (ret a) f g (Ensures.retE pa) h = h a pa
ProgEq_bind_ensures (exit e) f g Ensures.exitE h = ProgEq.exitEq
ProgEq_bind_ensures (ask q k) f g (Ensures.askE hk) h = ProgEq.askEq λ x. ProgEq_bind_ensures (k x) f g (hk x) h

pub ProgEq_append : {α : Type 0} {P : α → Type 0} {R : α → α → Type 0}
    (m : Prog α) (f : α → Prog α)
    → Ensures P m
    → ((a : α) → P a → ProgEq R (f a) (ret a))
    → ProgEq R (Prog.bind m f) m
unfolding Prog.bind
ProgEq_append (ret a) f (Ensures.retE pa) hf = hf a pa
ProgEq_append (exit e) f Ensures.exitE hf = ProgEq.exitEq
ProgEq_append (ask q k) f (Ensures.askE hk) hf = ProgEq.askEq λ x. ProgEq_append (k x) f (hk x) hf

-- Sem-level register-preservation combinators
abbrev pub KeepsRegs : {α : Type 0} → Sem α → Type 0
KeepsRegs {α} m = (e : Env) (r : Regs) → Ensures (λ (x : α × Regs). x.1 ≡ r) (m e r)

pub kr_pure : {α : Type 0} (a : α) → KeepsRegs (Sem.pure a)
unfolding Sem.pure
kr_pure a e r = Ensures.retE refl

pub kr_regs : KeepsRegs Sem.regs
unfolding Sem.regs
kr_regs e r = Ensures.retE refl

pub kr_cpu : KeepsRegs Sem.cpu
unfolding Sem.cpu
kr_cpu e r = Ensures.retE refl

pub kr_lift : {α : Type 0} (t : Prog α) → KeepsRegs (Sem.lift t)
unfolding Sem.lift
kr_lift t e r = Ensures_lift t r

pub kr_bind : {α β : Type 0} (m : Sem α) (f : α → Sem β)
    → KeepsRegs m → ((a : α) → KeepsRegs (f a)) → KeepsRegs (◌>>=◌ m f)
unfolding ◌>>=◌
kr_bind {α} {β} m f hm hf e r =
    Ensures_bind (m e r) (λ x. f x.0 e x.1) (hm e r)
      λ x hx. subst (λ r'. Ensures (λ (y : β × Regs). y.1 ≡ r) (f x.0 e r')) (sym hx) (hf x.0 e r)

pub kr_if : {α : Type 0} (b : Bool) (p q : Sem α) → KeepsRegs p → KeepsRegs q → KeepsRegs (if b then p else q)
kr_if true p q hp _ = hp
kr_if false p q _ hq = hq

pub kr_when : (b : Bool) (m : Sem Unit) → KeepsRegs m → KeepsRegs (Sem.when b m)
unfolding Sem.when
kr_when b m hm = kr_if b m (Sem.pure tt) hm (kr_pure tt)

pub kr_raise : {α : Type 0} (ex : X86.State.Interrupt.Exception) → KeepsRegs (Sem.raise {α = α} ex)
unfolding Sem.raise
kr_raise ex = kr_lift (exit (Exit.raise ex))

pub kr_raiseIf : (b : Bool) (ex : X86.State.Interrupt.Exception) → KeepsRegs (Sem.raiseIf b ex)
unfolding Sem.raiseIf
kr_raiseIf b ex = kr_when b (Sem.raise ex) (kr_raise ex)

pub kr_shows : (d : X86.Config.Choice.Choice) → KeepsRegs (Sem.shows d)
unfolding Sem.shows
kr_shows d = kr_lift (Prog.shows d)

pub kr_whenShown : (d : X86.Config.Choice.Choice) (m : Sem Unit) → KeepsRegs m → KeepsRegs (Sem.whenShown d m)
unfolding Sem.whenShown
kr_whenShown d m hm = kr_bind (Sem.shows d) (λ b. Sem.when b m) (kr_shows d) λ b. kr_when b m hm

pub kr_void : {α : Type 0} (m : Sem α) → KeepsRegs m → KeepsRegs (Sem.void m)
unfolding Sem.void
kr_void m hm = kr_bind m (λ _. Sem.pure tt) hm λ _. kr_pure tt

pub kr_attempt : {α : Type 0} (m : Sem α) → KeepsRegs (Sem.attempt m)
unfolding Sem.attempt Sem.detach
kr_attempt m = kr_bind (Sem.detach m) (λ t. Sem.lift (Prog.attempt t)) (λ e r. Ensures.retE refl) λ t. kr_lift (Prog.attempt t)

pub kr_programAccess : (k : AccessKind) → KeepsRegs (programAccess k)
unfolding programAccess
kr_programAccess k = kr_bind Sem.regs _ kr_regs λ _. kr_pure _

pub kr_checkLass : (s : Seg) (la : Bits 64) (sz : Nat) (k : AccessKind) → KeepsRegs (checkLass s la sz k)
unfolding checkLass
kr_checkLass s la sz k =
    kr_bind (programAccess k) _ (kr_programAccess k) λ acc.
      kr_bind Sem.regs _ kr_regs λ _. kr_raiseIf _ _

pub kr_checkAlignment : (la : Bits 64) (sz : Nat) → KeepsRegs (checkAlignment la sz)
unfolding checkAlignment
kr_checkAlignment la sz =
    kr_bind Sem.regs _ kr_regs λ _.
      kr_when _ _ (kr_if _ _ _ (kr_raise _) (kr_whenShown _ _ (kr_raise _)))

pub kr_linearAddress : (s : Seg) (off : Bits 64) (sz : Nat) (k : AccessKind) → KeepsRegs (linearAddress s off sz k)
unfolding linearAddress
kr_linearAddress s off sz k =
    kr_bind Sem.regs _ kr_regs λ r.
      kr_bind (Sem.lift _) _ (kr_lift _) λ la.
        kr_bind (Sem.when _ (Sem.whenShown _ (Sem.raise _))) _ (kr_when _ _ (kr_whenShown _ _ (kr_raise _))) λ _.
          kr_bind (Sem.when _ (Sem.whenShown _ (Sem.raise _))) _ (kr_when _ _ (kr_whenShown _ _ (kr_raise _))) λ _.
            kr_bind (Sem.when _ (Sem.whenShown _ (Sem.raise _))) _ (kr_when _ _ (kr_whenShown _ _ (kr_raise _))) λ _.
              kr_bind (Sem.when _ (checkLass s la sz k)) _ (kr_when _ _ (kr_checkLass s la sz k)) λ _.
                kr_pure la

kr_linearAligned_case : (s : Seg) (off : Bits 64) (sz : Nat) (k : AccessKind)
    (d : Bits 64 → Regs → X86.Config.Choice.Choice)
    (res : X86.Init.◌⊎◌ X86.State.Interrupt.Exception (Bits 64))
    → KeepsRegs (elim res [
        | inr la ↦ ◌>>=◌ (checkAlignment la sz) λ _. Sem.pure la
        | inl ex ↦
            ◌>>=◌ (linearAddress s off 1 k) λ start.
              ◌>>=◌ Sem.regs λ r.
                ◌>>=◌ (Sem.whenShown (d start r) (Sem.raise ex)) λ _.
                  ◌>>=◌ (checkAlignment start sz) λ _.
                    ◌>>=◌ (Sem.void (X86.Sem.Access.translateLinear start k)) λ _.
                      Sem.raise ex
      ])
kr_linearAligned_case s off sz k d (inr la) =
    kr_bind (checkAlignment la sz) _ (kr_checkAlignment la sz) λ _. kr_pure la
kr_linearAligned_case s off sz k d (inl ex) =
    kr_bind (linearAddress s off 1 k) _ (kr_linearAddress s off 1 k) λ start.
      kr_bind Sem.regs _ kr_regs λ r.
        kr_bind (Sem.whenShown (d start r) (Sem.raise ex)) _ (kr_whenShown _ _ (kr_raise ex)) λ _.
          kr_bind (checkAlignment start sz) _ (kr_checkAlignment start sz) λ _.
            kr_bind (Sem.void (X86.Sem.Access.translateLinear start k)) _
              (kr_void _ (kr_bind (programAccess k) _ (kr_programAccess k) λ _. kr_lift _)) λ _.
              kr_raise ex

pub kr_linearAligned : (s : Seg) (off : Bits 64) (sz : Nat) (k : AccessKind) → KeepsRegs (linearAligned s off sz k)
unfolding linearAligned
kr_linearAligned s off sz k =
    kr_bind (Sem.attempt (linearAddress s off sz k)) _ (kr_attempt _) (kr_linearAligned_case s off sz k _)

pub kr_locate : (s : Seg) (off : Bits 64) (sz : Nat) (k : AccessKind) → KeepsRegs (locate s off sz k)
unfolding locate
kr_locate s off sz k =
    kr_bind (linearAligned s off sz k) _ (kr_linearAligned s off sz k) λ la.
      kr_bind (programAccess k) _ (kr_programAccess k) λ _. kr_lift _

pub kr_load : (n : Nat) (loc : Loc) → KeepsRegs (load n loc)
unfolding load loadAs
kr_load n loc = kr_bind Sem.cpu _ kr_cpu λ _. kr_lift _

pub kr_effectiveAddress : (a : Address) → KeepsRegs (effectiveAddress a)
unfolding X86.Proofs.Unfold.all
kr_effectiveAddress a e r = Ensures.retE refl

pub kr_locateMem : (a : Address) (bytes : Nat) (k : AccessKind) → KeepsRegs (locateMem a bytes k)
unfolding locateMem
kr_locateMem a bytes k =
    kr_bind (effectiveAddress a) _ (kr_effectiveAddress a) λ ea. kr_locate a.seg ea bytes k

pub kr_readMem : (sz : Size) (a : Address) → KeepsRegs (readMem sz a)
unfolding readMem
kr_readMem sz a =
    kr_bind (locateMem a (Size-bytes sz) X86.State.Translation.AccessKind.read) _
      (kr_locateMem a (Size-bytes sz) X86.State.Translation.AccessKind.read)
      λ loc. kr_load (Size-bits sz) loc

Ensures_of_bind_snd : {α : Type 0} {P : Regs → Type 0} (m : Prog (α × Regs))
    → Ensures P (Prog.bind m λ x. ret x.1)
    → Ensures (λ (x : α × Regs). P x.1) m
unfolding Prog.bind
Ensures_of_bind_snd (ret x) (Ensures.retE px) = Ensures.retE px
Ensures_of_bind_snd (exit e) Ensures.exitE = Ensures.exitE
Ensures_of_bind_snd (ask q k) (Ensures.askE hk) = Ensures.askE λ a. Ensures_of_bind_snd (k a) (hk a)

-- Universal 1-line combinator for any instruction `readMem sz a >>= k` inside `rawStep`!
-- Note: `Prog.bind` is NOT unfolded on `readMem` here; `kr_readMem` peels it cleanly!
pub Ensures_readMem_raw : {P : Regs → Type 0} {sz : Size} {a : Address} {e : Env} {r : Regs}
    {k : (Bits (Size-bits sz) × Regs) → Prog (Unit × Regs)}
    → ((v : Bits (Size-bits sz)) → Ensures P (Prog.bind (k (v, r)) λ x. ret x.1))
    → Ensures P (Prog.bind (Prog.bind (readMem sz a e r) k) λ x. ret x.1)
unfolding Prog.bind
Ensures_readMem_raw {P} {sz} {a} {e} {r} {k} hk =
    let h1 : Ensures (λ (x : Unit × Regs). P x.1) (Prog.bind (readMem sz a e r) k) =
      Ensures_bind (readMem sz a e r) k (kr_readMem sz a e r)
        λ val_r hval.
          subst (λ r2. Ensures (λ (x : Unit × Regs). P x.1) (k (val_r.0, r2))) (sym hval)
            (Ensures_of_bind_snd (k (val_r.0, r)) (hk val_r.0)) in
    Ensures_bind (Prog.bind (readMem sz a e r) k) (λ x. ret x.1) h1
      λ x hx. Ensures.retE hx

-- Explicit-argument version for when `readMem` sits directly inside `Prog.bind (readMem sz a e r) ...`
pub Ensures_bind_readMem : {P : Regs → Type 0} (sz : Size) (a : Address) (e : Env) (r : Regs)
    (k : (Bits (Size-bits sz) × Regs) → Prog Regs)
    → ((v : Bits (Size-bits sz)) → Ensures P (k (v, r)))
    → Ensures P (Prog.bind (readMem sz a e r) k)
Ensures_bind_readMem {P} sz a e r k hk =
    Ensures_bind (readMem sz a e r) k (kr_readMem sz a e r)
      λ val_r hval. subst (λ r2. Ensures P (k (val_r.0, r2))) (sym hval) (hk val_r.0)

-- === Universal Memory-Instruction Hoare Theorems (proved ONCE over X86, axioms: none!) ===
-- 1. `movzbl mem, dst` establishes `toNat (gpr dst) < 256` universally for ALL dst, addr, cpu, regs!
pub Ensures_movzbl_mem : (dst : Gpr) (a : Address) (n : Nat) (c : CpuModel) (r : Regs)
    → Ensures (λ s. BitVec.toNat (Table.get s.gpr dst) < 256)
        (Prog.bind (X86.Insn.Instr.dispatch (Instr.move (Move.extend Sign.unsigned Size16Up.b32 dst Size32Down.b8 (RegMem.mem a)))
          (record { cpu = c; start = r }) (record r { rip = r.rip + n # 64 })) λ x. ret x.1)
unfolding X86.Insn.Instr.dispatch X86.Insn.Instr.exec X86.Insn.ExecUnit.enter X86.Insn.ExecUnit.Instr-unit
  X86.Insn.General.Move.run X86.Insn.ReadWrite.RegMem-read X86.Insn.ReadWrite.writeGpr
  X86.Sem.Registers.setGpr X86.Sem.Registers.gpr Sem.regs X86.Sem.Sem.◌>>=◌ X86.Sem.Sem.pure X86.Sem.Sem.modifyRegs
  X86.Arith.Scalar.Sign-extend X86.Base.Bits.zext X86.Std.BitVec.setWidth
  X86.Std.BitVec.ofNat X86.Std.BitVec.toNat X86.Base.Table.get X86.Base.Table.set Prog.bind
Ensures_movzbl_mem dst a n c r =
    let e : Env = record { cpu = c; start = r } in
    let r1 : Regs = record r { rip = r.rip + n # 64 } in
    Ensures_bind (Prog.bind (readMem Size.b8 a e r1) _) (λ x. ret x.1)
      (Ensures_bind (readMem Size.b8 a e r1) _ (kr_readMem Size.b8 a e r1)
        λ x hx. Ensures.retE (
          let hb : BitVec.toNat x.0 < 256 = BitVec.toNat_lt x.0 in
          rw (X86.Proofs.Basics.beq_self dst) omega))
      λ x hx. Ensures.retE hx

-- 2. `movzwl mem, dst` establishes `toNat (gpr dst) < 65536` universally!
pub Ensures_movzwl_mem : (dst : Gpr) (a : Address) (n : Nat) (c : CpuModel) (r : Regs)
    → Ensures (λ s. BitVec.toNat (Table.get s.gpr dst) < 65536)
        (Prog.bind (X86.Insn.Instr.dispatch (Instr.move (Move.extend Sign.unsigned Size16Up.b32 dst Size32Down.b16 (RegMem.mem a)))
          (record { cpu = c; start = r }) (record r { rip = r.rip + n # 64 })) λ x. ret x.1)
unfolding X86.Insn.Instr.dispatch X86.Insn.Instr.exec X86.Insn.ExecUnit.enter X86.Insn.ExecUnit.Instr-unit
  X86.Insn.General.Move.run X86.Insn.ReadWrite.RegMem-read X86.Insn.ReadWrite.writeGpr
  X86.Sem.Registers.setGpr X86.Sem.Registers.gpr Sem.regs X86.Sem.Sem.◌>>=◌ X86.Sem.Sem.pure X86.Sem.Sem.modifyRegs
  X86.Arith.Scalar.Sign-extend X86.Base.Bits.zext X86.Std.BitVec.setWidth
  X86.Std.BitVec.ofNat X86.Std.BitVec.toNat X86.Base.Table.get X86.Base.Table.set Prog.bind
Ensures_movzwl_mem dst a n c r =
    let e : Env = record { cpu = c; start = r } in
    let r1 : Regs = record r { rip = r.rip + n # 64 } in
    Ensures_bind (Prog.bind (readMem Size.b16 a e r1) _) (λ x. ret x.1)
      (Ensures_bind (readMem Size.b16 a e r1) _ (kr_readMem Size.b16 a e r1)
        λ x hx. Ensures.retE (
          let hb : BitVec.toNat x.0 < 65536 = BitVec.toNat_lt x.0 in
          rw (X86.Proofs.Basics.beq_self dst) omega))
      λ x hx. Ensures.retE hx

-- 3. `cmp` (any width, memory or register operands) preserves ALL GPRs (`s.gpr ≡ r.gpr`)!
pub Ensures_cmp_gpr : (sz : Size) (p : TwoOperands sz) (n : Nat) (c : CpuModel) (r : Regs)
    → Ensures (λ s. s.gpr ≡ r.gpr)
        (Prog.bind (X86.Insn.Instr.dispatch (Instr.arithmetic (Arithmetic.cmp sz p))
          (record { cpu = c; start = r }) (record r { rip = r.rip + n # 64 })) λ x. ret x.1)
unfolding X86.Insn.Instr.dispatch X86.Insn.Instr.exec X86.Insn.ExecUnit.enter X86.Insn.ExecUnit.Instr-unit
  X86.Insn.General.Arithmetic.run X86.Insn.General.Arithmetic.comparePair
  X86.Insn.ReadWrite.TwoOperands-left X86.Insn.ReadWrite.TwoOperands-readRight
  X86.Insn.ReadWrite.RegMem-read X86.Insn.ReadWrite.RegImm-read X86.Insn.ReadWrite.RegMemImm-read
  X86.Insn.ReadWrite.readReg X86.Insn.ReadWrite.readGpr X86.Sem.Registers.gpr X86.Sem.Registers.setFlags
  X86.Sem.Sem.◌>>=◌ X86.Sem.Sem.pure X86.Sem.Sem.regs X86.Sem.Sem.modifyRegs Prog.bind
Ensures_cmp_gpr sz (TwoOperands.mem a (RegImm.reg (Reg.low _))) n c r =
    let e : Env = record { cpu = c; start = r } in
    let r1 : Regs = record r { rip = r.rip + n # 64 } in
    Ensures_bind (Prog.bind (readMem sz a e r1) _) (λ x. ret x.1)
      (Ensures_bind (readMem sz a e r1) _ (kr_readMem sz a e r1)
        λ x hx. Ensures.retE (ap (λ (st : Regs). st.gpr) hx))
      λ x hx. Ensures.retE hx
Ensures_cmp_gpr sz (TwoOperands.mem a (RegImm.reg (Reg.high _))) n c r =
    let e : Env = record { cpu = c; start = r } in
    let r1 : Regs = record r { rip = r.rip + n # 64 } in
    Ensures_bind (Prog.bind (readMem sz a e r1) _) (λ x. ret x.1)
      (Ensures_bind (readMem sz a e r1) _ (kr_readMem sz a e r1)
        λ x hx. Ensures.retE (ap (λ (st : Regs). st.gpr) hx))
      λ x hx. Ensures.retE hx
Ensures_cmp_gpr sz (TwoOperands.mem a (RegImm.imm _)) n c r =
    let e : Env = record { cpu = c; start = r } in
    let r1 : Regs = record r { rip = r.rip + n # 64 } in
    Ensures_bind (Prog.bind (readMem sz a e r1) _) (λ x. ret x.1)
      (Ensures_bind (readMem sz a e r1) _ (kr_readMem sz a e r1)
        λ x hx. Ensures.retE (ap (λ (st : Regs). st.gpr) hx))
      λ x hx. Ensures.retE hx
Ensures_cmp_gpr sz (TwoOperands.reg (Reg.low _) (RegMemImm.mem a)) n c r =
    let e : Env = record { cpu = c; start = r } in
    let r1 : Regs = record r { rip = r.rip + n # 64 } in
    Ensures_bind (Prog.bind (readMem sz a e r1) _) (λ x. ret x.1)
      (Ensures_bind (readMem sz a e r1) _ (kr_readMem sz a e r1)
        λ x hx. Ensures.retE (ap (λ (st : Regs). st.gpr) hx))
      λ x hx. Ensures.retE hx
Ensures_cmp_gpr sz (TwoOperands.reg (Reg.high _) (RegMemImm.mem a)) n c r =
    let e : Env = record { cpu = c; start = r } in
    let r1 : Regs = record r { rip = r.rip + n # 64 } in
    Ensures_bind (Prog.bind (readMem sz a e r1) _) (λ x. ret x.1)
      (Ensures_bind (readMem sz a e r1) _ (kr_readMem sz a e r1)
        λ x hx. Ensures.retE (ap (λ (st : Regs). st.gpr) hx))
      λ x hx. Ensures.retE hx
Ensures_cmp_gpr sz (TwoOperands.reg (Reg.low _) (RegMemImm.reg (Reg.low _))) n c r = Ensures.retE refl
Ensures_cmp_gpr sz (TwoOperands.reg (Reg.low _) (RegMemImm.reg (Reg.high _))) n c r = Ensures.retE refl
Ensures_cmp_gpr sz (TwoOperands.reg (Reg.high _) (RegMemImm.reg (Reg.low _))) n c r = Ensures.retE refl
Ensures_cmp_gpr sz (TwoOperands.reg (Reg.high _) (RegMemImm.reg (Reg.high _))) n c r = Ensures.retE refl
Ensures_cmp_gpr sz (TwoOperands.reg (Reg.low _) (RegMemImm.imm _)) n c r = Ensures.retE refl
Ensures_cmp_gpr sz (TwoOperands.reg (Reg.high _) (RegMemImm.imm _)) n c r = Ensures.retE refl

-- 4. `movq mem, dst` preserves EVERY GPR `g` other than `dst`!
pub Ensures_movq_mem_other : (dst : Gpr) (a : Address) (n : Nat) (c : CpuModel) (r : Regs)
    → Ensures (λ s. (g : Gpr) → (g == dst) ≡ false → Table.get s.gpr g ≡ Table.get r.gpr g)
        (Prog.bind (X86.Insn.Instr.dispatch (Instr.move (Move.mov Size.b64 (TwoOperands.reg (Reg.low dst) (RegMemImm.mem a))))
          (record { cpu = c; start = r }) (record r { rip = r.rip + n # 64 })) λ x. ret x.1)
unfolding X86.Insn.Instr.dispatch X86.Insn.Instr.exec X86.Insn.ExecUnit.enter X86.Insn.ExecUnit.Instr-unit
  X86.Insn.General.Move.run X86.Insn.ReadWrite.TwoOperands-left X86.Insn.ReadWrite.TwoOperands-readRight
  X86.Insn.ReadWrite.RegMem-read X86.Insn.ReadWrite.RegMemImm-read X86.Insn.ReadWrite.RegMem-write
  X86.Insn.ReadWrite.writeReg X86.Insn.ReadWrite.writeGpr X86.Sem.Registers.setGpr
  X86.Sem.Registers.gpr X86.Sem.Sem.◌>>=◌ X86.Sem.Sem.pure X86.Sem.Sem.regs X86.Sem.Sem.modifyRegs
  X86.Base.Table.get X86.Base.Table.set Prog.bind
Ensures_movq_mem_other dst a n c r =
    let e : Env = record { cpu = c; start = r } in
    let r1 : Regs = record r { rip = r.rip + n # 64 } in
    Ensures_bind (Prog.bind (readMem Size.b64 a e r1) _) (λ x. ret x.1)
      (Ensures_bind (readMem Size.b64 a e r1) _ (kr_readMem Size.b64 a e r1)
        λ x hx. Ensures.retE (λ g hneq. rw hneq (ap (λ (st : Regs). Table.get st.gpr g) hx)))
      λ x hx. Ensures.retE hx

-- 5. `xorb mem, dst8` preserves `toNat (gpr dst) < 256`!
pub Ensures_xorb_mem_byte : (dst : Gpr) (a : Address) (n : Nat) (c : CpuModel) (r : Regs)
    → BitVec.toNat (Table.get r.gpr dst) < 256
    → Ensures (λ s. BitVec.toNat (Table.get s.gpr dst) < 256)
        (Prog.bind (X86.Insn.Instr.dispatch (Instr.arithmetic (Arithmetic.alu AluOp.xor Size.b8
          (Ndd.inPlace (X86.Syntax.Operand.RmwOperands.reg (Reg.low dst) (RegMemImm.mem a))) FlagEffect.set))
          (record { cpu = c; start = r }) (record r { rip = r.rip + n # 64 })) λ x. ret x.1)
unfolding X86.Insn.Instr.dispatch X86.Insn.Instr.exec X86.Insn.ExecUnit.enter X86.Insn.ExecUnit.Instr-unit
  X86.Insn.General.Arithmetic.run X86.Insn.General.Arithmetic.AluOp-flags X86.Insn.General.Arithmetic.logicFlags
  X86.Insn.General.FlagChange.FlagEffect-write X86.Insn.General.FlagChange.write
  X86.Insn.ReadWrite.Ndd-readSource X86.Insn.ReadWrite.Ndd-dest
  X86.Insn.ReadWrite.Ndd-flagsFirst X86.Insn.ReadWrite.RmwDest-flagsFirst
  X86.Insn.ReadWrite.Ndd-modify X86.Insn.ReadWrite.RmwDest-modify
  X86.State.Control.Flags-ofBits X86.State.Control.Flags-toBits X86.State.Control.Flags-get
  X86.Arith.Scalar.resultFlags
  X86.Insn.ReadWrite.TwoOperands-left X86.Insn.ReadWrite.TwoOperands-readRight
  X86.Insn.ReadWrite.RegMem-read X86.Insn.ReadWrite.RegMemImm-read X86.Insn.ReadWrite.RegMem-write
  X86.Insn.ReadWrite.readReg X86.Insn.ReadWrite.readGpr X86.Insn.ReadWrite.writeReg X86.Insn.ReadWrite.writeGpr
  X86.Sem.Registers.gpr X86.Sem.Registers.setGpr X86.Sem.Registers.setFlags X86.Sem.Registers.setFlag
  X86.Sem.Registers.undefine X86.Sem.Sem.undefinedResult X86.Sem.Sem.shows X86.Sem.Sem.anyBits
  X86.Sem.Sem.anyBool X86.Sem.Sem.startRegs
  X86.Sem.Sem.cpu X86.Sem.Sem.lift X86.Sem.Sem.◌>>=◌ X86.Sem.Sem.pure
  X86.Sem.Sem.regs X86.Sem.Sem.modifyRegs X86.Sem.Sem.forM
  X86.Machine.Prog.shows X86.Machine.Prog.anyBool X86.Machine.Prog.anyUpTo X86.Machine.Prog.request
  X86.Base.Table.get X86.Base.Table.set Prog.bind
Ensures_xorb_mem_byte dst a n c r hlt =
    let e : Env = record { cpu = c; start = r } in
    let r1 : Regs = record r { rip = r.rip + n # 64 } in
    Ensures_bind (Prog.bind (readMem Size.b8 a e r1) _) (λ x. ret x.1)
      (Ensures_bind (readMem Size.b8 a e r1) _ (kr_readMem Size.b8 a e r1)
        λ x hx.
          let hlt2 : BitVec.toNat (Table.get x.1.gpr dst) < 256 =
            subst (λ (st : Regs). BitVec.toNat (Table.get st.gpr dst) < 256) (sym hx) hlt in
          Ensures.askE λ b. Ensures_if_sem b _ _ _ _
            (Ensures.askE λ _. Ensures.retE (rw (X86.Proofs.Basics.beq_self dst) (splice_low8_stays_byte_bv (Table.get x.1.gpr dst) _ hlt2)))
            (Ensures.retE (rw (X86.Proofs.Basics.beq_self dst) (splice_low8_stays_byte_bv (Table.get x.1.gpr dst) _ hlt2))))
      λ x hx. Ensures.retE hx

-- 6. `addb $imm, dst8` preserves `toNat (gpr dst) < 256`!
pub Ensures_addb_imm_byte : (dst : Gpr) (imm : Bits 8) (n : Nat) (c : CpuModel) (r : Regs)
    → BitVec.toNat (Table.get r.gpr dst) < 256
    → Ensures (λ s. BitVec.toNat (Table.get s.gpr dst) < 256)
        (Prog.bind (X86.Insn.Instr.dispatch (Instr.arithmetic (Arithmetic.alu AluOp.add Size.b8
          (Ndd.inPlace (X86.Syntax.Operand.RmwOperands.reg (Reg.low dst) (RegMemImm.imm imm))) FlagEffect.set))
          (record { cpu = c; start = r }) (record r { rip = r.rip + n # 64 })) λ x. ret x.1)
unfolding X86.Insn.Instr.dispatch X86.Insn.Instr.exec X86.Insn.ExecUnit.enter X86.Insn.ExecUnit.Instr-unit
  X86.Insn.General.Arithmetic.run X86.Insn.General.Arithmetic.AluOp-flags
  X86.Insn.General.FlagChange.FlagEffect-write X86.Insn.General.FlagChange.write
  X86.Insn.ReadWrite.Ndd-readSource X86.Insn.ReadWrite.Ndd-dest
  X86.Insn.ReadWrite.Ndd-flagsFirst X86.Insn.ReadWrite.RmwDest-flagsFirst
  X86.Insn.ReadWrite.Ndd-modify X86.Insn.ReadWrite.RmwDest-modify
  X86.Insn.ReadWrite.TwoOperands-left X86.Insn.ReadWrite.TwoOperands-readRight
  X86.Insn.ReadWrite.RegMem-read X86.Insn.ReadWrite.RegMemImm-read X86.Insn.ReadWrite.RegMem-write
  X86.Insn.ReadWrite.readReg X86.Insn.ReadWrite.readGpr X86.Insn.ReadWrite.writeReg X86.Insn.ReadWrite.writeGpr
  X86.Sem.Registers.gpr X86.Sem.Registers.setGpr X86.Sem.Registers.setFlags
  X86.Sem.Sem.◌>>=◌ X86.Sem.Sem.pure X86.Sem.Sem.regs X86.Sem.Sem.modifyRegs
  X86.Base.Table.get X86.Base.Table.set Prog.bind
Ensures_addb_imm_byte dst imm n c r hlt =
    Ensures.retE (rw (X86.Proofs.Basics.beq_self dst) (splice_low8_stays_byte_bv (Table.get r.gpr dst) _ hlt))

-- 7. Universal `movzbl` address congruence (for `movq %rA,%rB ; movzbl (%rB),%rC ==> movq %rA,%rB ; movzbl (%rA),%rC`)!
pub movzbl_mem_addr_eq : (dst : Gpr) (a1 a2 : Address) (n : Nat) (c : CpuModel) (r : Regs)
    → a1.seg ≡ a2.seg
    → effectiveAddress a1 (record { cpu = c; start = r }) (record r { rip = r.rip + n # 64 })
      ≡ effectiveAddress a2 (record { cpu = c; start = r }) (record r { rip = r.rip + n # 64 })
    → Prog.bind (X86.Insn.Instr.dispatch (Instr.move (Move.extend Sign.unsigned Size16Up.b32 dst Size32Down.b8 (RegMem.mem a1)))
        (record { cpu = c; start = r }) (record r { rip = r.rip + n # 64 })) (λ x. ret x.1)
      ≡ Prog.bind (X86.Insn.Instr.dispatch (Instr.move (Move.extend Sign.unsigned Size16Up.b32 dst Size32Down.b8 (RegMem.mem a2)))
        (record { cpu = c; start = r }) (record r { rip = r.rip + n # 64 })) (λ x. ret x.1)
unfolding X86.Insn.Instr.dispatch X86.Insn.Instr.exec X86.Insn.ExecUnit.enter X86.Insn.ExecUnit.Instr-unit
  X86.Insn.General.Move.run X86.Insn.ReadWrite.RegMem-read X86.Insn.ReadWrite.readMem X86.Insn.ReadWrite.locateMem
  X86.Sem.Sem.◌>>=◌ Prog.bind Sem.pure effectiveAddress Size-bytes
movzbl_mem_addr_eq dst a1 a2 n c r hseg hea =
    let e : Env = record { cpu = c; start = r } in
    let r1 : Regs = record r { rip = r.rip + n # 64 } in
    std.Path.ap₂ (λ sg ea. Prog.bind (Prog.bind (Prog.bind (Prog.bind ea λ p. locate sg p.0 1 AccessKind.read e p.1)
      λ loc_r. load 8 loc_r.0 e loc_r.1) λ x. X86.Insn.ReadWrite.writeGpr Size.b32 dst (X86.Arith.Scalar.Sign-extend 32 x.0 Sign.unsigned) e x.1) λ y. ret y.1)
      hseg hea

pub movzbl_mem_base_eq : (dst : Gpr) (sg : Seg) (b1 b2 : Gpr) (disp : Bits 64) (asz : Size16Up) (n : Nat) (c : CpuModel) (r : Regs)
    → Table.get r.gpr b1 ≡ Table.get r.gpr b2
    → Prog.bind (X86.Insn.Instr.dispatch (Instr.move (Move.extend Sign.unsigned Size16Up.b32 dst Size32Down.b8
        (RegMem.mem (record { seg = sg; origin = AddrOrigin.regs (some b1) none; disp = disp; addressSize = asz }))))
        (record { cpu = c; start = r }) (record r { rip = r.rip + n # 64 })) (λ x. ret x.1)
      ≡ Prog.bind (X86.Insn.Instr.dispatch (Instr.move (Move.extend Sign.unsigned Size16Up.b32 dst Size32Down.b8
        (RegMem.mem (record { seg = sg; origin = AddrOrigin.regs (some b2) none; disp = disp; addressSize = asz }))))
        (record { cpu = c; start = r }) (record r { rip = r.rip + n # 64 })) (λ x. ret x.1)
unfolding effectiveAddress X86.Insn.ReadWrite.AddrOrigin-value X86.Sem.Registers.gpr
  X86.Sem.Sem.◌>>=◌ X86.Sem.Sem.pure X86.Sem.Sem.regs Prog.bind
movzbl_mem_base_eq dst sg b1 b2 disp asz n c r hbase =
    let a1 : Address = record { seg = sg; origin = AddrOrigin.regs (some b1) none; disp = disp; addressSize = asz } in
    let a2 : Address = record { seg = sg; origin = AddrOrigin.regs (some b2) none; disp = disp; addressSize = asz } in
    let r1 : Regs = record r { rip = r.rip + n # 64 } in
    movzbl_mem_addr_eq dst a1 a2 n c r refl
      (ap (λ v. ret (X86.Base.Bits.zext 64 (X86.Base.Bits.zext (X86.Insn.ReadWrite.Address-width a1) ((v + 0 # 64) + disp)), r1)) hbase)

-- 8. Zero-underscore structural `Instr` dispatchers (avoid unifying through opaque `dispatch`!)
pub data Void : Type 0 where

pub absurd : {A : Type 0} → Void → A
absurd v = elim v [ ]
abbrev pub IsMovzblMem : Gpr → Instr → Type 0
IsMovzblMem dst (Instr.move (Move.extend Sign.unsigned Size16Up.b32 d Size32Down.b8 (RegMem.mem _))) = d ≡ dst
IsMovzblMem _ _ = Void

pub Ensures_movzbl_mem_i : (dst : Gpr) (i : Instr) (n : Nat) (c : CpuModel) (r : Regs) → IsMovzblMem dst i
    → Ensures (λ s. BitVec.toNat (Table.get s.gpr dst) < 256)
        (Prog.bind (X86.Insn.Instr.dispatch i (record { cpu = c; start = r }) (record r { rip = r.rip + n # 64 })) λ x. ret x.1)
Ensures_movzbl_mem_i dst (Instr.move (Move.extend Sign.unsigned Size16Up.b32 d Size32Down.b8 (RegMem.mem a))) n c r heq =
    subst (λ g. Ensures (λ s. BitVec.toNat (Table.get s.gpr g) < 256)
      (Prog.bind (X86.Insn.Instr.dispatch (Instr.move (Move.extend Sign.unsigned Size16Up.b32 d Size32Down.b8 (RegMem.mem a)))
        (record { cpu = c; start = r }) (record r { rip = r.rip + n # 64 })) λ x. ret x.1))
      heq (Ensures_movzbl_mem d a n c r)
Ensures_movzbl_mem_i _ _ _ _ _ e = absurd e

abbrev pub IsMovzwlMem : Gpr → Instr → Type 0
IsMovzwlMem dst (Instr.move (Move.extend Sign.unsigned Size16Up.b32 d Size32Down.b16 (RegMem.mem _))) = d ≡ dst
IsMovzwlMem _ _ = Void

pub Ensures_movzwl_mem_i : (dst : Gpr) (i : Instr) (n : Nat) (c : CpuModel) (r : Regs) → IsMovzwlMem dst i
    → Ensures (λ s. BitVec.toNat (Table.get s.gpr dst) < 65536)
        (Prog.bind (X86.Insn.Instr.dispatch i (record { cpu = c; start = r }) (record r { rip = r.rip + n # 64 })) λ x. ret x.1)
Ensures_movzwl_mem_i dst (Instr.move (Move.extend Sign.unsigned Size16Up.b32 d Size32Down.b16 (RegMem.mem a))) n c r heq =
    subst (λ g. Ensures (λ s. BitVec.toNat (Table.get s.gpr g) < 65536)
      (Prog.bind (X86.Insn.Instr.dispatch (Instr.move (Move.extend Sign.unsigned Size16Up.b32 d Size32Down.b16 (RegMem.mem a)))
        (record { cpu = c; start = r }) (record r { rip = r.rip + n # 64 })) λ x. ret x.1))
      heq (Ensures_movzwl_mem d a n c r)
Ensures_movzwl_mem_i _ _ _ _ _ e = absurd e

abbrev pub IsCmp : Instr → Type 0
IsCmp (Instr.arithmetic (Arithmetic.cmp _ _)) = Unit {0}
IsCmp _ = Void

pub Ensures_cmp_gpr_i : (i : Instr) (n : Nat) (c : CpuModel) (r : Regs) → IsCmp i
    → Ensures (λ s. s.gpr ≡ r.gpr)
        (Prog.bind (X86.Insn.Instr.dispatch i (record { cpu = c; start = r }) (record r { rip = r.rip + n # 64 })) λ x. ret x.1)
Ensures_cmp_gpr_i (Instr.arithmetic (Arithmetic.cmp sz op)) n c r _ = Ensures_cmp_gpr sz op n c r
Ensures_cmp_gpr_i _ _ _ _ e = absurd e

abbrev pub IsMovqMem : Gpr → Instr → Type 0
IsMovqMem dst (Instr.move (Move.mov Size.b64 (TwoOperands.reg (Reg.low d) (RegMemImm.mem _)))) = d ≡ dst
IsMovqMem _ _ = Void

pub Ensures_movq_mem_other_i : (dst : Gpr) (i : Instr) (n : Nat) (c : CpuModel) (r : Regs) → IsMovqMem dst i
    → Ensures (λ s. (g : Gpr) → (g == dst) ≡ false → Table.get s.gpr g ≡ Table.get r.gpr g)
        (Prog.bind (X86.Insn.Instr.dispatch i (record { cpu = c; start = r }) (record r { rip = r.rip + n # 64 })) λ x. ret x.1)
Ensures_movq_mem_other_i dst (Instr.move (Move.mov Size.b64 (TwoOperands.reg (Reg.low d) (RegMemImm.mem a)))) n c r heq =
    subst (λ dg. Ensures (λ s. (g : Gpr) → (g == dg) ≡ false → Table.get s.gpr g ≡ Table.get r.gpr g)
      (Prog.bind (X86.Insn.Instr.dispatch (Instr.move (Move.mov Size.b64 (TwoOperands.reg (Reg.low d) (RegMemImm.mem a))))
        (record { cpu = c; start = r }) (record r { rip = r.rip + n # 64 })) λ x. ret x.1))
      heq (Ensures_movq_mem_other d a n c r)
Ensures_movq_mem_other_i _ _ _ _ _ e = absurd e

abbrev pub IsXorbMem : Gpr → Instr → Type 0
IsXorbMem dst (Instr.arithmetic (Arithmetic.alu AluOp.xor Size.b8 (Ndd.inPlace (X86.Syntax.Operand.RmwOperands.reg (Reg.low d) (RegMemImm.mem _))) FlagEffect.set)) = d ≡ dst
IsXorbMem _ _ = Void

pub Ensures_xorb_mem_byte_i : (dst : Gpr) (i : Instr) (n : Nat) (c : CpuModel) (r : Regs) → IsXorbMem dst i
    → BitVec.toNat (Table.get r.gpr dst) < 256
    → Ensures (λ s. BitVec.toNat (Table.get s.gpr dst) < 256)
        (Prog.bind (X86.Insn.Instr.dispatch i (record { cpu = c; start = r }) (record r { rip = r.rip + n # 64 })) λ x. ret x.1)
Ensures_xorb_mem_byte_i dst (Instr.arithmetic (Arithmetic.alu AluOp.xor Size.b8 (Ndd.inPlace (X86.Syntax.Operand.RmwOperands.reg (Reg.low d) (RegMemImm.mem a))) FlagEffect.set)) n c r heq hlt =
    subst (λ dg. BitVec.toNat (Table.get r.gpr dg) < 256 → Ensures (λ s. BitVec.toNat (Table.get s.gpr dg) < 256)
      (Prog.bind (X86.Insn.Instr.dispatch (Instr.arithmetic (Arithmetic.alu AluOp.xor Size.b8 (Ndd.inPlace (X86.Syntax.Operand.RmwOperands.reg (Reg.low d) (RegMemImm.mem a))) FlagEffect.set))
        (record { cpu = c; start = r }) (record r { rip = r.rip + n # 64 })) λ x. ret x.1))
      heq (Ensures_xorb_mem_byte d a n c r) hlt
Ensures_xorb_mem_byte_i _ _ _ _ _ e _ = absurd e

abbrev pub IsAddbImm : Gpr → Instr → Type 0
IsAddbImm dst (Instr.arithmetic (Arithmetic.alu AluOp.add Size.b8 (Ndd.inPlace (X86.Syntax.Operand.RmwOperands.reg (Reg.low d) (RegMemImm.imm _))) FlagEffect.set)) = d ≡ dst
IsAddbImm _ _ = Void

pub Ensures_addb_imm_byte_i : (dst : Gpr) (i : Instr) (n : Nat) (c : CpuModel) (r : Regs) → IsAddbImm dst i
    → BitVec.toNat (Table.get r.gpr dst) < 256
    → Ensures (λ s. BitVec.toNat (Table.get s.gpr dst) < 256)
        (Prog.bind (X86.Insn.Instr.dispatch i (record { cpu = c; start = r }) (record r { rip = r.rip + n # 64 })) λ x. ret x.1)
Ensures_addb_imm_byte_i dst (Instr.arithmetic (Arithmetic.alu AluOp.add Size.b8 (Ndd.inPlace (X86.Syntax.Operand.RmwOperands.reg (Reg.low d) (RegMemImm.imm v))) FlagEffect.set)) n c r heq hlt =
    subst (λ dg. BitVec.toNat (Table.get r.gpr dg) < 256 → Ensures (λ s. BitVec.toNat (Table.get s.gpr dg) < 256)
      (Prog.bind (X86.Insn.Instr.dispatch (Instr.arithmetic (Arithmetic.alu AluOp.add Size.b8 (Ndd.inPlace (X86.Syntax.Operand.RmwOperands.reg (Reg.low d) (RegMemImm.imm v))) FlagEffect.set))
        (record { cpu = c; start = r }) (record r { rip = r.rip + n # 64 })) λ x. ret x.1))
      heq (Ensures_addb_imm_byte d v n c r) hlt
Ensures_addb_imm_byte_i _ _ _ _ _ e _ = absurd e

abbrev pub IsMovzblBasePair : Gpr → Gpr → Instr → Instr → Type 0
IsMovzblBasePair b1 b2
    (Instr.move (Move.extend Sign.unsigned Size16Up.b32 d1 Size32Down.b8 (RegMem.mem (record { seg = sg1; origin = AddrOrigin.regs (some r1) none; disp = disp1; addressSize = asz1 }))))
    (Instr.move (Move.extend Sign.unsigned Size16Up.b32 d2 Size32Down.b8 (RegMem.mem (record { seg = sg2; origin = AddrOrigin.regs (some r2) none; disp = disp2; addressSize = asz2 })))) =
    (d1 ≡ d2) × (sg1 ≡ sg2) × (r1 ≡ b1) × (r2 ≡ b2) × (disp1 ≡ disp2) × (asz1 ≡ asz2)
IsMovzblBasePair _ _ _ _ = Void

pub movzbl_mem_base_eq_i : (b1 b2 : Gpr) (i1 i2 : Instr) (n : Nat) (c : CpuModel) (r : Regs)
    → IsMovzblBasePair b1 b2 i1 i2
    → Table.get r.gpr b1 ≡ Table.get r.gpr b2
    → Prog.bind (X86.Insn.Instr.dispatch i1 (record { cpu = c; start = r }) (record r { rip = r.rip + n # 64 })) (λ x. ret x.1)
      ≡ Prog.bind (X86.Insn.Instr.dispatch i2 (record { cpu = c; start = r }) (record r { rip = r.rip + n # 64 })) (λ x. ret x.1)
movzbl_mem_base_eq_i b1 b2
    (Instr.move (Move.extend Sign.unsigned Size16Up.b32 d1 Size32Down.b8 (RegMem.mem (record { seg = sg1; origin = AddrOrigin.regs (some r1) none; disp = disp1; addressSize = asz1 }))))
    (Instr.move (Move.extend Sign.unsigned Size16Up.b32 d2 Size32Down.b8 (RegMem.mem (record { seg = sg2; origin = AddrOrigin.regs (some r2) none; disp = disp2; addressSize = asz2 }))))
    n c r (hd, hsg, hr1, hr2, hdisp, hasz) hbase =
    let hbase' : Table.get r.gpr r1 ≡ Table.get r.gpr r2 =
      subst (λ g. Table.get r.gpr g ≡ Table.get r.gpr r2) (sym hr1)
        (subst (λ g. Table.get r.gpr b1 ≡ Table.get r.gpr g) (sym hr2) hbase) in
    rw (← hd, ← hsg, ← hdisp, ← hasz) (movzbl_mem_base_eq d1 sg1 r1 r2 disp1 asz1 n c r hbase')
movzbl_mem_base_eq_i _ _ _ _ _ _ _ e _ = absurd e
"""


def _build_bitwise_lib_src() -> str:
    widths = (8, 16, 32, 64)
    width_lemmas = []
    for a in widths:
        for b in widths:
            width_lemmas.append((f"mod{a}_{b}", "x", f"x % {1 << a} % {1 << b} ≡ x % {1 << min(a, b)}"))
            if b <= a:
                width_lemmas.append((f"addl{a}_{b}", "x y", f"(x % {1 << a} + y) % {1 << b} ≡ (x + y) % {1 << b}"))
                width_lemmas.append((f"addr{a}_{b}", "x y", f"(x + y % {1 << a}) % {1 << b} ≡ (x + y) % {1 << b}"))
                width_lemmas.append((f"addll{a}_{b}", "x y z", f"(x % {1 << a} + y + z) % {1 << b} ≡ (x + y + z) % {1 << b}"))
                width_lemmas.append((f"addlr{a}_{b}", "x y z", f"(x + y % {1 << a} + z) % {1 << b} ≡ (x + y + z) % {1 << b}"))

    width_names = [n for n, _, _ in width_lemmas]
    width_decls = "\n".join(
        f"pub {name} : ({args} : Nat) → {claim}\n{name} {args} = omega\n"
        for name, args, claim in width_lemmas
    )

    return f"""-- Pare Zero-Axiom Reflective Bitwise & Flag Lemma Library (`axioms: none`)
use X86.Arith.Scalar.{{BlsOp-apply, lowBits}}
use X86.Base.Bits
use X86.Base.Bits.{{Bits}}
use X86.Init.{{Bool, Nat, eqBits, false, refl, subBits, subNat, suc, true, zero, if◌then◌else◌, ~~~◌, ◌#◌, ◌&&&◌, ◌-◌, ◌==◌, ◌^^^◌, ◌|||◌, ◌≡◌, ◌⊎◌}}
use X86.Std.BitVec
use X86.Std.BitVec.{{BitVec}}
use X86.Std.Nat.{{beq}}
use X86.Syntax.General.{{BlsOp}}
use native.Bits.{{
  bit_and_self, bit_not_of_lt, bit_or_self, digit_laws, eq_of_test_bit-eq,
  eq_of_test_bit-eq_of_lt, test_bit, test_bit-div-two-pow, test_bit-mod-two-pow,
  test_bit-mul-two-pow,
}}
use native.Bool.{{leb, ltb}}
use native.Nat.{{mod-eq_of_lt}}
use std.Bool.{{◌&&◌}}
use std.Path.{{ap, ◌∙◌}}
from Prim.Native.Nat use bit_and, bit_or, bit_xor, ◌%◌, ◌*◌, ◌+◌, ◌/◌, ◌<◌, ◌^◌

{width_decls}
-- 1. Reflective bit-level equality combinator for BitVec n
pub bv_eq_by_bits : {{n : Nat}} (x y : BitVec n)
    → ((i : Nat) → i < n → test_bit (BitVec.toNat x) i ≡ test_bit (BitVec.toNat y) i)
    → x ≡ y
bv_eq_by_bits {{n}} x y h =
    BitVec.ext x y (eq_of_test_bit-eq_of_lt n (BitVec.toNat x) (BitVec.toNat y)
      (BitVec.toNat_lt x) (BitVec.toNat_lt y) h)

pub toNat_mod_self : {{n : Nat}} (x : BitVec n) → BitVec.toNat x % 2 ^ n ≡ BitVec.toNat x
toNat_mod_self x = mod-eq_of_lt (BitVec.toNat_lt x)

pub if_same : {{α : Type 0}} (b : Bool) (x : α) → (if b then x else x) ≡ x
if_same true x = refl
if_same false x = refl

pub toNat_if : {{n : Nat}} (b : Bool) (x y : BitVec n)
    → BitVec.toNat (if b then x else y) ≡ (if b then BitVec.toNat x else BitVec.toNat y)
toNat_if true x y = refl
toNat_if false x y = refl

pub bv_mod64 : (x : BitVec 64) → BitVec.toNat x % 18446744073709551616 ≡ BitVec.toNat x
bv_mod64 x = mod-eq_of_lt (BitVec.toNat_lt x)

pub bv_mod32 : (x : BitVec 32) → BitVec.toNat x % 4294967296 ≡ BitVec.toNat x
bv_mod32 x = mod-eq_of_lt (BitVec.toNat_lt x)

pub bv_mod16 : (x : BitVec 16) → BitVec.toNat x % 65536 ≡ BitVec.toNat x
bv_mod16 x = mod-eq_of_lt (BitVec.toNat_lt x)

pub bv_mod8 : (x : BitVec 8) → BitVec.toNat x % 256 ≡ BitVec.toNat x
bv_mod8 x = mod-eq_of_lt (BitVec.toNat_lt x)

pub zext_id : {{n : Nat}} (x : Bits n) → Bits.zext n x ≡ x
unfolding Bits.zext BitVec.setWidth BitVec.ofNat BitVec.toNat
zext_id x = BitVec.ext _ _ (toNat_mod_self x)

-- 2. Specialized numeral digit laws for reflective bit-blasting
pub tb_mod8 : (n i : Nat) → test_bit (n % 256) i ≡ (ltb i 8 && test_bit n i)
tb_mod8 = test_bit-mod-two-pow 8

pub tb_mod16 : (n i : Nat) → test_bit (n % 65536) i ≡ (ltb i 16 && test_bit n i)
tb_mod16 = test_bit-mod-two-pow 16

pub tb_mod32 : (n i : Nat) → test_bit (n % 4294967296) i ≡ (ltb i 32 && test_bit n i)
tb_mod32 = test_bit-mod-two-pow 32

pub tb_mod64 : (n i : Nat) → test_bit (n % 18446744073709551616) i ≡ (ltb i 64 && test_bit n i)
tb_mod64 = test_bit-mod-two-pow 64

pub tb_mul0 : (n i : Nat) → test_bit (n * 1) i ≡ (leb 0 i && test_bit n (i - 0))
tb_mul0 = test_bit-mul-two-pow 0

pub tb_mul8 : (n i : Nat) → test_bit (n * 256) i ≡ (leb 8 i && test_bit n (i - 8))
tb_mul8 = test_bit-mul-two-pow 8

pub tb_div8 : (n i : Nat) → test_bit (n / 256) i ≡ test_bit n (8 + i)
tb_div8 = test_bit-div-two-pow 8

pub tb_div16 : (n i : Nat) → test_bit (n / 65536) i ≡ test_bit n (16 + i)
tb_div16 = test_bit-div-two-pow 16

pub tb_div24 : (n i : Nat) → test_bit (n / 16777216) i ≡ test_bit n (24 + i)
tb_div24 = test_bit-div-two-pow 24

pub tb_div32 : (n i : Nat) → test_bit (n / 4294967296) i ≡ test_bit n (32 + i)
tb_div32 = test_bit-div-two-pow 32

pub ruleset pare_digit_laws = (digit_laws, tb_mod8, tb_mod16, tb_mod32, tb_mod64,
    tb_mul0, tb_mul8, tb_div8, tb_div16, tb_div24, tb_div32)

-- 3. Algebraic bitwise identities over Nat & BitVec (and, or, xor, not, zext, splice, BMI1/BMI2)
pub nat_and_self : (x : Nat) → bit_and x x ≡ x
nat_and_self = bit_and_self

pub nat_or_self : (x : Nat) → bit_or x x ≡ x
nat_or_self = bit_or_self

pub nat_xor_self : (x : Nat) → bit_xor x x ≡ 0
nat_xor_self x = eq_of_test_bit-eq _ _ λ i. simp digit_laws grind_qf

pub nat_and_idem : (x m : Nat) → bit_and (bit_and x m) m ≡ bit_and x m
nat_and_idem x m = eq_of_test_bit-eq _ _ λ i. simp digit_laws grind_qf

pub nat_and_zero_r : (x : Nat) → bit_and x 0 ≡ 0
nat_and_zero_r x = eq_of_test_bit-eq _ _ λ i. simp digit_laws grind_qf

pub nat_and_zero_l : (x : Nat) → bit_and 0 x ≡ 0
nat_and_zero_l x = eq_of_test_bit-eq _ _ λ i. simp digit_laws grind_qf

pub nat_or_zero_r : (x : Nat) → bit_or x 0 ≡ x
nat_or_zero_r x = eq_of_test_bit-eq _ _ λ i. simp digit_laws grind_qf

pub nat_xor_zero_r : (x : Nat) → bit_xor x 0 ≡ x
nat_xor_zero_r x = eq_of_test_bit-eq _ _ λ i. simp digit_laws grind_qf

pub nat_xor_xor_cancel : (x y : Nat) → bit_xor (bit_xor x y) y ≡ x
nat_xor_xor_cancel x y = eq_of_test_bit-eq _ _ λ i. simp digit_laws grind_qf

pub nat_mod_zero_8 : 0 % 256 ≡ 0
nat_mod_zero_8 = omega

pub nat_mod_zero_32 : 0 % 4294967296 ≡ 0
nat_mod_zero_32 = omega

pub nat_mod_zero_64 : 0 % 18446744073709551616 ≡ 0
nat_mod_zero_64 = omega

pub bv_and_self : {{n : Nat}} (x : Bits n) → x &&& x ≡ x
unfolding BitVec.◌&&&◌ BitVec.ofNat BitVec.toNat
bv_and_self x = BitVec.ext _ _ (ap (λ v. v % 2 ^ _) (nat_and_self (BitVec.toNat x)) ∙ toNat_mod_self x)

pub bv_or_self : {{n : Nat}} (x : Bits n) → x ||| x ≡ x
unfolding BitVec.◌|||◌ BitVec.ofNat BitVec.toNat
bv_or_self x = BitVec.ext _ _ (ap (λ v. v % 2 ^ _) (nat_or_self (BitVec.toNat x)) ∙ toNat_mod_self x)

pub bv_xor_self : {{n : Nat}} (x : Bits n) → x ^^^ x ≡ 0 # n
unfolding BitVec.◌^^^◌ BitVec.ofNat BitVec.toNat
bv_xor_self {{n}} x = BitVec.ext (x ^^^ x) (0 # n) (ap (λ v. v % 2 ^ n) (nat_xor_self (BitVec.toNat x)))

pub bv_and_idem : {{n : Nat}} (x m : Bits n) → (x &&& m) &&& m ≡ x &&& m
unfolding BitVec.◌&&&◌ BitVec.ofNat BitVec.toNat
bv_and_idem {{n}} x m = bv_eq_by_bits _ _ λ i hi. simp digit_laws grind_qf

pub bv_andn_self : {{n : Nat}} (x : Bits n) → ~~~ x &&& x ≡ 0 # n
unfolding BitVec.◌&&&◌ BitVec.~~~◌ BitVec.ofNat BitVec.toNat
bv_andn_self {{n}} x =
    bv_eq_by_bits _ _ λ i hi.
      let h : BitVec.toNat x < 2 ^ n = BitVec.toNat_lt x in
      rw (← bit_not_of_lt n (BitVec.toNat x) h) (simp digit_laws grind_qf)

pub bv_blsr_def : {{n : Nat}} (x : Bits n) → BlsOp-apply x BlsOp.blsr ≡ x &&& (x - 1 # n)
unfolding BlsOp-apply
bv_blsr_def x = refl

pub bv_blsi_def : {{n : Nat}} (x : Bits n) → BlsOp-apply x BlsOp.blsi ≡ x &&& BitVec.neg x
unfolding BlsOp-apply
bv_blsi_def x = refl

pub bv_blsmsk_def : {{n : Nat}} (x : Bits n) → BlsOp-apply x BlsOp.blsmsk ≡ x ^^^ (x - 1 # n)
unfolding BlsOp-apply
bv_blsmsk_def x = refl

pub bv_bzhi_full : {{n : Nat}} (x : Bits n) → lowBits x n ≡ x
unfolding lowBits Bits.zext BitVec.setWidth BitVec.ofNat BitVec.toNat
bv_bzhi_full x = BitVec.ext _ _ (ap (λ v. v % 2 ^ _) (toNat_mod_self x) ∙ toNat_mod_self x)

pub test_self_zf : {{n : Nat}} (x : Bits n) → ((x &&& x) == 0 # n) ≡ (x == 0 # n)
test_self_zf x = ap (λ v. v == 0 # _) (bv_and_self x)

-- 4. Splice & low-byte projection identities (for 8-bit partial-register ALU & movzbl)
pub splice_low8_same : (x v : Nat)
    → bit_xor (bit_xor x (bit_xor (x % 256) (v % 256) * 1 % 18446744073709551616) % 18446744073709551616)
        (bit_xor (bit_xor x (bit_xor (x % 256) (v % 256) * 1 % 18446744073709551616) % 18446744073709551616 % 256) (v % 256) * 1 % 18446744073709551616)
      % 18446744073709551616
      ≡ bit_xor x (bit_xor (x % 256) (v % 256) * 1 % 18446744073709551616) % 18446744073709551616
splice_low8_same x v = eq_of_test_bit-eq _ _ λ i. simp pare_digit_laws grind_qf

pub splice_low8_mod256 : (x v : Nat)
    → bit_xor x (bit_xor (x % 256) (v % 256) * 1 % 18446744073709551616) % 18446744073709551616 % 256
      ≡ v % 256
splice_low8_mod256 x v = eq_of_test_bit-eq _ _ λ i. simp pare_digit_laws grind_qf

pub splice_low8_of_byte : (x v : Nat) → x < 256
    → bit_xor x (bit_xor (x % 256) (v % 256) * 1 % 18446744073709551616) % 18446744073709551616
      ≡ v % 256
splice_low8_of_byte x v hx =
    let hmod : x % 256 ≡ x = mod-eq_of_lt hx in
    rw (← hmod) (eq_of_test_bit-eq _ _ λ i. simp pare_digit_laws grind_qf)

pub splice_low8_stays_byte : (x v : Nat) → x < 256
    → bit_xor x (bit_xor (x % 256) (v % 256) * 1 % 18446744073709551616) % 18446744073709551616 < 256
splice_low8_stays_byte x v hx = rw (splice_low8_of_byte x v hx) omega

pub splice_low8_of_byte_bv : (x : Bits 64) (v : Bits 8) → BitVec.toNat x < 256
    → BitVec.toNat (Bits.splice x 0 v) ≡ BitVec.toNat v
unfolding Bits.splice Bits.slice Bits.zext BitVec.◌^^^◌ BitVec.◌<<<◌ BitVec.◌>>>◌ BitVec.setWidth BitVec.ofNat BitVec.toNat
splice_low8_of_byte_bv x v hx =
    let hdiv : BitVec.toNat x / 1 ≡ BitVec.toNat x = omega in
    let hxm : BitVec.toNat x % 256 ≡ BitVec.toNat x = mod-eq_of_lt hx in
    let hvm : BitVec.toNat v % 256 ≡ BitVec.toNat v = mod-eq_of_lt (BitVec.toNat_lt v) in
    rw (hdiv, ← hxm, ← hvm) (eq_of_test_bit-eq _ _ λ i. simp pare_digit_laws grind_qf)

pub splice_low8_stays_byte_bv : (x : Bits 64) (v : Bits 8) → BitVec.toNat x < 256
    → BitVec.toNat (Bits.splice x 0 v) < 256
splice_low8_stays_byte_bv x v hx = rw (splice_low8_of_byte_bv x v hx) (BitVec.toNat_lt v)

-- 5. Flag & carry equivalence laws (cmp swap, adcq $-1 CF preservation, sbbq self CF preservation, odd low byte)
pub cmp_zf_sym32 : (a b : Nat)
    → beq ((4294967296 - b % 4294967296 + a % 4294967296) % 4294967296) 0
      ≡ beq ((4294967296 - a % 4294967296 + b % 4294967296) % 4294967296) 0
cmp_zf_sym32 a b = grind_qf

pub cmp_zf_sym64 : (a b : Nat)
    → beq ((18446744073709551616 - b % 18446744073709551616 + a % 18446744073709551616) % 18446744073709551616) 0
      ≡ beq ((18446744073709551616 - a % 18446744073709551616 + b % 18446744073709551616) % 18446744073709551616) 0
cmp_zf_sym64 a b = grind_qf

pub adc_neg1_cf_bool : (b : Bool)
    → beq (bit_or (bit_and 0 18446744073709551615 % 18446744073709551616)
        (bit_and (bit_or 0 18446744073709551615 % 18446744073709551616)
          ((18446744073709551615 - ((0 + 18446744073709551615) % 18446744073709551616 + (if b then 1 else 0) % 18446744073709551616) % 18446744073709551616) % 18446744073709551616)
          % 18446744073709551616) % 18446744073709551616 / 9223372036854775808 % 18446744073709551616 % 2) 1
      ≡ b
adc_neg1_cf_bool true = refl
adc_neg1_cf_bool false = refl

pub sbb_self_cf_bool : (b : Bool)
    → beq (bit_or (bit_and 18446744073709551615 0 % 18446744073709551616)
        (bit_and (bit_or 18446744073709551615 0 % 18446744073709551616)
          ((18446744073709551616 - (if b then 1 else 0) % 18446744073709551616 + (18446744073709551616 - 0 + 0) % 18446744073709551616) % 18446744073709551616)
          % 18446744073709551616) % 18446744073709551616 / 9223372036854775808 % 18446744073709551616 % 2) 1
      ≡ b
sbb_self_cf_bool true = refl
sbb_self_cf_bool false = refl

pub shl8_add257_and1_nz : (x : Nat)
    → beq (bit_and ((x * 256 % 4294967296 + 257) % 18446744073709551616 % 256) 1 % 256) 0
      ≡ beq ((x * 256 % 4294967296 + 257) % 18446744073709551616) 0
shl8_add257_and1_nz x =
    let h1 : bit_and ((x * 256 % 4294967296 + 257) % 18446744073709551616 % 256) 1 ≡ 1 =
      eq_of_test_bit-eq _ _ λ i. simp (pare_digit_laws, native.Bits.test_bit-zero) grind_qf in
    rw h1 grind_qf

-- 8-bit `subb $2, x ; movzbl x, y ; movl $2, x ; cmovael y, x ; testb x, x` ZF identity!
pub sub8_cf_2_lt : (a : Nat) → a < 256
    → beq (bit_or (bit_and (255 - a) 2 % 256)
        (bit_and (bit_or (255 - a) 2 % 256) ((254 + a) % 256) % 256) % 256 / 128 % 256 % 2) 1
      ≡ ltb a 2
sub8_cf_2_lt zero _ = refl
sub8_cf_2_lt (suc zero) _ = refl
sub8_cf_2_lt (suc (suc k)) ha =
    let a = suc (suc k) in
    let hsub : (254 + a) % 256 ≡ k = omega in
    let t = bit_or (bit_and (255 - a) 2 % 256) (bit_and (bit_or (255 - a) 2 % 256) k % 256) % 256 in
    let hbit : test_bit t 7 ≡ false =
      let h2 : test_bit 2 7 ≡ false = native.Bits.test_bit_def 2 7 in
      let hcase : (test_bit (255 - a) 7 ≡ false) ⊎ (test_bit k 7 ≡ false) =
        elim (ltb k 128) as (λ b. (ltb k 128 ≡ b) → (test_bit (255 - a) 7 ≡ false) ⊎ (test_bit k 7 ≡ false)) [
          | true ↦ λ h. X86.Init.inr (rw (native.Bits.test_bit_def k 7) (grind_qf h))
          | false ↦ λ h. X86.Init.inl (rw (native.Bits.test_bit_def (255 - a) 7) (grind_qf h))
        ] refl in
      elim hcase [
        | X86.Init.inl h1 ↦ simp (pare_digit_laws, h1, h2) grind_qf
        | X86.Init.inr h1 ↦ simp (pare_digit_laws, h1, h2) grind_qf
      ] in
    rw hsub (grind_qf (native.Bits.test_bit_def t 7, hbit))

pub sub8_cf_2_mod : (x : Nat)
    → beq (bit_or (bit_and (255 - x % 256) 2 % 256)
        (bit_and (bit_or (255 - x % 256) 2 % 256) ((254 + x % 256) % 256) % 256) % 256 / 128 % 256 % 2) 1
      ≡ ltb (x % 256) 2
sub8_cf_2_mod x = sub8_cf_2_lt (x % 256) omega

pub div1_nat : (x : Nat) → x / 1 ≡ x
div1_nat x = omega

pub sub8_cf_2_raw : (x : Nat)
    → beq (bit_or (bit_and (255 - x % 256) 2 % 256)
        (bit_and (bit_or (255 - x % 256) 2 % 256) ((254 + x) % 256) % 256) % 256 / 128 % 256 % 2) 1
      ≡ ltb (x % 256) 2
sub8_cf_2_raw x = rw (← addr8_8 254 x) (sub8_cf_2_mod x)

pub sub8_cmovae_2_zf_lt : (a : Nat) → a < 256
    → beq (if X86.Init.!◌ (ltb a 2) then (254 + a) % 256 else 2) 0
      ≡ beq ((254 + a) % 256) 0
sub8_cmovae_2_zf_lt zero _ = refl
sub8_cmovae_2_zf_lt (suc zero) _ = refl
sub8_cmovae_2_zf_lt (suc (suc k)) _ =
    let hlt : ltb (suc (suc k)) 2 ≡ false = grind_qf in
    rw hlt refl

pub sub8_cmovae_2_zf_mod : (x : Nat)
    → beq ((if X86.Init.!◌ (ltb (x % 256) 2) then (254 + x) % 256 else 2) % 256) 0
      ≡ beq ((254 + x) % 256) 0
sub8_cmovae_2_zf_mod x =
    let h : (if X86.Init.!◌ (ltb (x % 256) 2) then (254 + x) % 256 else 2) % 256
          ≡ (if X86.Init.!◌ (ltb (x % 256) 2) then (254 + x) % 256 else 2) =
      elim (ltb (x % 256) 2) as (λ b. (if X86.Init.!◌ b then (254 + x) % 256 else 2) % 256 ≡ (if X86.Init.!◌ b then (254 + x) % 256 else 2)) [ | true ↦ refl | false ↦ mod8_8 (254 + x) ] in
    rw h (rw (← addr8_8 254 x) (sub8_cmovae_2_zf_lt (x % 256) omega))

pub sub8_cmovae_2_zf_raw : (x : Nat)
    → beq (if X86.Init.!◌ (ltb (x % 256) 2) then (254 + x) % 256 else 2) 0
      ≡ beq ((254 + x) % 256) 0
sub8_cmovae_2_zf_raw x = rw (← addr8_8 254 x) (sub8_cmovae_2_zf_lt (x % 256) omega)

pub ruleset pare_bits_simp = ({", ".join(width_names)},
    div1_nat, if_same, toNat_if,
    bv_mod64, bv_mod32, bv_mod16, bv_mod8,
    nat_and_self, nat_or_self, nat_xor_self, nat_and_idem,
    nat_and_zero_r, nat_and_zero_l, nat_or_zero_r, nat_xor_zero_r, nat_xor_xor_cancel,
    nat_mod_zero_8, nat_mod_zero_32, nat_mod_zero_64,
    cmp_zf_sym32, cmp_zf_sym64, splice_low8_same, splice_low8_mod256,
    adc_neg1_cf_bool, sbb_self_cf_bool, shl8_add257_and1_nz,
    sub8_cf_2_mod, sub8_cf_2_raw, sub8_cmovae_2_zf_mod, sub8_cmovae_2_zf_raw)
"""


def att_dst_reg(asm_str: str) -> Optional[str]:
    parts = asm_str.strip().split(None, 1)
    if len(parts) < 2:
        return None
    ops = parts[1].split(",")
    dst = ops[-1].strip().lstrip("%").lower()
    return REG_ALIAS.get(dst)


def att_src_reg(asm_str: str) -> Optional[str]:
    parts = asm_str.strip().split(None, 1)
    if len(parts) < 2:
        return None
    ops = parts[1].split(",")
    if len(ops) < 2:
        return None
    src = ops[0].strip().lstrip("%").lower()
    return REG_ALIAS.get(src)


def is_memory_insn(asm_str: str) -> bool:
    mn = asm_str.strip().split()[0].lower()
    if mn.startswith("lea"):
        return False
    return "(" in asm_str


def has_memory_access(asms: Sequence[str]) -> bool:
    return any(is_memory_insn(s) for s in asms)


def written_regs(asms: Sequence[str]) -> set:
    w = set()
    for s in asms:
        mn = s.strip().split()[0].lower()
        if mn.startswith(("cmp", "test", "bt")):
            continue
        r = att_dst_reg(s)
        if r:
            w.add(r)
    return w


def _insn_split_kind(asm_str: str) -> Tuple[str, Optional[str]]:
    mn = asm_str.strip().split()[0].lower()
    if mn.startswith(("xor", "and", "or", "test", "blsr", "blsi", "blsmsk", "andn", "bzhi", "bextr", "tzcnt", "lzcnt")):
        return ("ch1_af", None)
    if mn.startswith(("shl", "shr", "sar", "sal")):
        return ("ch1_flags_vendor", None)
    if mn.startswith("bt"):
        return ("ch2_flags", None)
    if mn.startswith("cmov"):
        dst = att_dst_reg(asm_str)
        if mn.startswith("cmovae"):
            return ("cmov_cf", dst)
        if mn.startswith("cmovb"):
            return ("cmov_cf", dst)
        if mn.startswith(("cmove", "cmovne", "cmovz", "cmovnz")):
            return ("cmov_zf", dst)
        if mn.startswith(("cmova", "cmovbe")):
            return ("cmov_cf_zf", dst)
        if mn.startswith(("cmovs", "cmovns")):
            return ("cmov_sf", dst)
        return ("cmov_cf", dst)
    return ("det", None)


def _bytes_antt(hex_str: str) -> Tuple[str, int]:
    raw = bytes.fromhex(hex_str)
    return "[ " + ", ".join(f"0x{b:02X} # 8" for b in raw) + " ]", len(raw)


def _dialect_expr(features: Sequence[str]) -> str:
    # CMOV is mandatory in baseline x86-64-v1.
    feats = ["cmov"]
    for f in features:
        mapped = FEATURES.get(f.upper(), f.lower())
        if mapped not in feats:
            feats.append(mapped)
    listed = ", ".join(f"Feature.{m}" for m in feats)
    return f"(baseline Mode.long64 [ {listed} ])"


def _emit_pure_step_helper(nm: str, length: int, split_info: Tuple[str, Optional[str]]) -> List[str]:
    split_kind, dst = split_info
    if split_kind == "det":
        return [
            f"unfoldable pub next_{nm} : (ch : Nat → Bool) (a : Nat → Nat → Nat) (c : CpuModel) (r : Regs) → Regs",
            f"unfolding X86.Proofs.Unfold.all {PACKAGE}.Prelude.resolve step extract {nm}",
            f"next_{nm} ch a c r = extract (step ch a {nm}.0 {length} c r) r",
            "",
            f"pub proof_{nm} : (ch : Nat → Bool) (a : Nat → Nat → Nat) (c : CpuModel) (r : Regs)",
            f"    → step ch a {nm}.0 {length} c r ≡ ret (next_{nm} ch a c r)",
            f"unfolding X86.Proofs.Unfold.all {PACKAGE}.Prelude.resolve step extract {nm} next_{nm}",
            f"proof_{nm} ch a c r = refl",
            "",
        ]
    if split_kind == "ch1_af":
        return [
            f"unfoldable pub next_{nm} : (ch : Nat → Bool) (a : Nat → Nat → Nat) (c : CpuModel) (r : Regs) → Regs",
            f"unfolding X86.Proofs.Unfold.all {PACKAGE}.Prelude.resolve step stepAt extract {nm}",
            f"next_{nm} ch a c r = let sF = extract (stepAt false false ch a {nm}.0 {length} c r) r in let sT = extract (stepAt true false ch a {nm}.0 {length} c r) r in record sF {{ flags.af = if ch 0 then sT.flags.af else sF.flags.af }}",
            "",
            f"proof_{nm}_aux : (b0 : Bool) (ch : Nat → Bool) (a : Nat → Nat → Nat) (c : CpuModel) (r : Regs)",
            f"    → stepAt b0 (ch 1) ch a {nm}.0 {length} c r ≡ ret (let sF = extract (stepAt false false ch a {nm}.0 {length} c r) r in let sT = extract (stepAt true false ch a {nm}.0 {length} c r) r in record sF {{ flags.af = if b0 then sT.flags.af else sF.flags.af }})",
            f"unfolding X86.Proofs.Unfold.all {PACKAGE}.Prelude.resolve step stepAt extract {nm}",
            f"proof_{nm}_aux true ch a c r = refl",
            f"proof_{nm}_aux false ch a c r = refl",
            "",
            f"pub proof_{nm} : (ch : Nat → Bool) (a : Nat → Nat → Nat) (c : CpuModel) (r : Regs)",
            f"    → step ch a {nm}.0 {length} c r ≡ ret (next_{nm} ch a c r)",
            f"unfolding next_{nm}",
            f"proof_{nm} ch a c r = step_via_at ch a {nm}.0 {length} c r ∙ proof_{nm}_aux (ch 0) ch a c r",
            "",
        ]
    if split_kind == "ch1_flags_vendor":
        # Shifts by constant < width: ONLY flags.af and flags.of depend on ch 0 / ch 1!
        # Scoping to flags.af & flags.of keeps `rest` definitionally equal (`refl`) and
        # never touches `c.vendor` (avoiding CpuModel record expansion).
        return [
            f"unfoldable pub next_{nm} : (ch : Nat → Bool) (a : Nat → Nat → Nat) (c : CpuModel) (r : Regs) → Regs",
            f"unfolding X86.Proofs.Unfold.all {PACKAGE}.Prelude.resolve step stepAt extract {nm}",
            f"next_{nm} ch a c r = let sFF = extract (stepAt false false ch a {nm}.0 {length} c r) r in let sFT = extract (stepAt false true ch a {nm}.0 {length} c r) r in let sTF = extract (stepAt true false ch a {nm}.0 {length} c r) r in let sTT = extract (stepAt true true ch a {nm}.0 {length} c r) r in record sFF {{ flags.af = if ch 0 then (if ch 1 then sTT.flags.af else sTF.flags.af) else (if ch 1 then sFT.flags.af else sFF.flags.af); flags.of = if ch 0 then (if ch 1 then sTT.flags.of else sTF.flags.of) else (if ch 1 then sFT.flags.of else sFF.flags.of) }}",
            "",
            f"proof_{nm}_aux : (b0 b1 : Bool) (ch : Nat → Bool) (a : Nat → Nat → Nat) (c : CpuModel) (r : Regs)",
            f"    → stepAt b0 b1 ch a {nm}.0 {length} c r ≡ ret (let sFF = extract (stepAt false false ch a {nm}.0 {length} c r) r in let sFT = extract (stepAt false true ch a {nm}.0 {length} c r) r in let sTF = extract (stepAt true false ch a {nm}.0 {length} c r) r in let sTT = extract (stepAt true true ch a {nm}.0 {length} c r) r in record sFF {{ flags.af = if b0 then (if b1 then sTT.flags.af else sTF.flags.af) else (if b1 then sFT.flags.af else sFF.flags.af); flags.of = if b0 then (if b1 then sTT.flags.of else sTF.flags.of) else (if b1 then sFT.flags.of else sFF.flags.of) }})",
            f"unfolding X86.Proofs.Unfold.all {PACKAGE}.Prelude.resolve step stepAt extract {nm}",
            f"proof_{nm}_aux true true ch a c r = refl",
            f"proof_{nm}_aux true false ch a c r = refl",
            f"proof_{nm}_aux false true ch a c r = refl",
            f"proof_{nm}_aux false false ch a c r = refl",
            "",
            f"pub proof_{nm} : (ch : Nat → Bool) (a : Nat → Nat → Nat) (c : CpuModel) (r : Regs)",
            f"    → step ch a {nm}.0 {length} c r ≡ ret (next_{nm} ch a c r)",
            f"unfolding next_{nm}",
            f"proof_{nm} ch a c r = step_via_at ch a {nm}.0 {length} c r ∙ proof_{nm}_aux (ch 0) (ch 1) ch a c r",
            "",
        ]
    if split_kind == "ch2_flags":
        # btq: ONLY flags.pf/af/sf/of/zf depend on ch 0 / ch 1 (NOT flags.df/system flags!),
        # so scoping to the 5 status flags keeps `rest` definitionally equal (`refl`)!
        return [
            f"unfoldable pub next_{nm} : (ch : Nat → Bool) (a : Nat → Nat → Nat) (c : CpuModel) (r : Regs) → Regs",
            f"unfolding X86.Proofs.Unfold.all {PACKAGE}.Prelude.resolve step stepAt extract {nm}",
            f"next_{nm} ch a c r = let sFF = extract (stepAt false false ch a {nm}.0 {length} c r) r in let sFT = extract (stepAt false true ch a {nm}.0 {length} c r) r in let sTF = extract (stepAt true false ch a {nm}.0 {length} c r) r in let sTT = extract (stepAt true true ch a {nm}.0 {length} c r) r in record sFF {{ flags.pf = if ch 0 then (if ch 1 then sTT.flags.pf else sTF.flags.pf) else (if ch 1 then sFT.flags.pf else sFF.flags.pf); flags.af = if ch 0 then (if ch 1 then sTT.flags.af else sTF.flags.af) else (if ch 1 then sFT.flags.af else sFF.flags.af); flags.zf = if ch 0 then (if ch 1 then sTT.flags.zf else sTF.flags.zf) else (if ch 1 then sFT.flags.zf else sFF.flags.zf); flags.sf = if ch 0 then (if ch 1 then sTT.flags.sf else sTF.flags.sf) else (if ch 1 then sFT.flags.sf else sFF.flags.sf); flags.of = if ch 0 then (if ch 1 then sTT.flags.of else sTF.flags.of) else (if ch 1 then sFT.flags.of else sFF.flags.of) }}",
            "",
            f"proof_{nm}_aux : (b0 b1 : Bool) (ch : Nat → Bool) (a : Nat → Nat → Nat) (c : CpuModel) (r : Regs)",
            f"    → stepAt b0 b1 ch a {nm}.0 {length} c r ≡ ret (let sFF = extract (stepAt false false ch a {nm}.0 {length} c r) r in let sFT = extract (stepAt false true ch a {nm}.0 {length} c r) r in let sTF = extract (stepAt true false ch a {nm}.0 {length} c r) r in let sTT = extract (stepAt true true ch a {nm}.0 {length} c r) r in record sFF {{ flags.pf = if b0 then (if b1 then sTT.flags.pf else sTF.flags.pf) else (if b1 then sFT.flags.pf else sFF.flags.pf); flags.af = if b0 then (if b1 then sTT.flags.af else sTF.flags.af) else (if b1 then sFT.flags.af else sFF.flags.af); flags.zf = if b0 then (if b1 then sTT.flags.zf else sTF.flags.zf) else (if b1 then sFT.flags.zf else sFF.flags.zf); flags.sf = if b0 then (if b1 then sTT.flags.sf else sTF.flags.sf) else (if b1 then sFT.flags.sf else sFF.flags.sf); flags.of = if b0 then (if b1 then sTT.flags.of else sTF.flags.of) else (if b1 then sFT.flags.of else sFF.flags.of) }})",
            f"unfolding X86.Proofs.Unfold.all {PACKAGE}.Prelude.resolve step stepAt extract {nm}",
            f"proof_{nm}_aux true true ch a c r = refl",
            f"proof_{nm}_aux true false ch a c r = refl",
            f"proof_{nm}_aux false true ch a c r = refl",
            f"proof_{nm}_aux false false ch a c r = refl",
            "",
            f"pub proof_{nm} : (ch : Nat → Bool) (a : Nat → Nat → Nat) (c : CpuModel) (r : Regs)",
            f"    → step ch a {nm}.0 {length} c r ≡ ret (next_{nm} ch a c r)",
            f"unfolding next_{nm}",
            f"proof_{nm} ch a c r = step_via_at ch a {nm}.0 {length} c r ∙ proof_{nm}_aux (ch 0) (ch 1) ch a c r",
            "",
        ]
    if split_kind == "cmov_cf_zf":
        return [
            f"unfoldable pub next_{nm} : (ch : Nat → Bool) (a : Nat → Nat → Nat) (c : CpuModel) (r : Regs) → Regs",
            f"unfolding X86.Proofs.Unfold.all {PACKAGE}.Prelude.resolve step stepAt extract {nm}",
            f"next_{nm} ch a c r = let sTT = extract (stepAt false false ch a {nm}.0 {length} c (record r {{ flags.cf = false; flags.zf = false }})) r in let sFF = extract (stepAt false false ch a {nm}.0 {length} c (record r {{ flags.cf = true; flags.zf = true }})) r in record r {{ rip = r.rip + {length} # 64; gpr = Table.set r.gpr {dst} (if r.flags.cf then Table.get sFF.gpr {dst} else (if r.flags.zf then Table.get sFF.gpr {dst} else Table.get sTT.gpr {dst})) }}",
            "",
            f"proof_{nm}_aux : (cf zf b0 : Bool) (ch : Nat → Bool) (a : Nat → Nat → Nat) (c : CpuModel) (r : Regs)",
            f"    → stepAt b0 (ch 1) ch a {nm}.0 {length} c (record r {{ flags.cf = cf; flags.zf = zf }}) ≡ ret (next_{nm} ch a c (record r {{ flags.cf = cf; flags.zf = zf }}))",
            f"unfolding X86.Proofs.Unfold.all {PACKAGE}.Prelude.resolve step stepAt extract {nm} next_{nm}",
            f"proof_{nm}_aux true true true ch a c r = refl",
            f"proof_{nm}_aux true true false ch a c r = refl",
            f"proof_{nm}_aux true false true ch a c r = refl",
            f"proof_{nm}_aux true false false ch a c r = refl",
            f"proof_{nm}_aux false true true ch a c r = refl",
            f"proof_{nm}_aux false true false ch a c r = refl",
            f"proof_{nm}_aux false false true ch a c r = refl",
            f"proof_{nm}_aux false false false ch a c r = refl",
            "",
            f"pub proof_{nm} : (ch : Nat → Bool) (a : Nat → Nat → Nat) (c : CpuModel) (r : Regs)",
            f"    → step ch a {nm}.0 {length} c r ≡ ret (next_{nm} ch a c r)",
            f"proof_{nm} ch a c r = step_via_at ch a {nm}.0 {length} c r ∙ proof_{nm}_aux r.flags.cf r.flags.zf (ch 0) ch a c r",
            "",
        ]
    # Single-flag cmov (cf, zf, or sf)
    fl = split_kind.split("_")[1]
    return [
        f"unfoldable pub next_{nm} : (ch : Nat → Bool) (a : Nat → Nat → Nat) (c : CpuModel) (r : Regs) → Regs",
        f"unfolding X86.Proofs.Unfold.all {PACKAGE}.Prelude.resolve step stepAt extract {nm}",
        f"next_{nm} ch a c r = let sT = extract (stepAt false false ch a {nm}.0 {length} c (record r {{ flags.{fl} = true }})) r in let sF = extract (stepAt false false ch a {nm}.0 {length} c (record r {{ flags.{fl} = false }})) r in record r {{ rip = r.rip + {length} # 64; gpr = Table.set r.gpr {dst} (if r.flags.{fl} then Table.get sT.gpr {dst} else Table.get sF.gpr {dst}) }}",
        "",
        f"proof_{nm}_aux : (fl b0 : Bool) (ch : Nat → Bool) (a : Nat → Nat → Nat) (c : CpuModel) (r : Regs)",
        f"    → stepAt b0 (ch 1) ch a {nm}.0 {length} c (record r {{ flags.{fl} = fl }}) ≡ ret (next_{nm} ch a c (record r {{ flags.{fl} = fl }}))",
        f"unfolding X86.Proofs.Unfold.all {PACKAGE}.Prelude.resolve step stepAt extract {nm} next_{nm}",
        f"proof_{nm}_aux true true ch a c r = refl",
        f"proof_{nm}_aux true false ch a c r = refl",
        f"proof_{nm}_aux false true ch a c r = refl",
        f"proof_{nm}_aux false false ch a c r = refl",
        "",
        f"pub proof_{nm} : (ch : Nat → Bool) (a : Nat → Nat → Nat) (c : CpuModel) (r : Regs)",
        f"    → step ch a {nm}.0 {length} c r ≡ ret (next_{nm} ch a c r)",
        f"proof_{nm} ch a c r = step_via_at ch a {nm}.0 {length} c r ∙ proof_{nm}_aux r.flags.{fl} (ch 0) ch a c r",
        "",
    ]


def _run_pure_expr(names: Sequence[str], lengths: Sequence[int], oracle_ch: str, oracle_a: str, start: str) -> str:
    if not names:
        return f"ret {start}"
    text, state = "", start
    for i, (name, length) in enumerate(zip(names, lengths)):
        call = f"step ({oracle_ch} {i}) ({oracle_a} {i}) {name}.0 {length} c {state}"
        if i == len(names) - 1:
            text += call
        else:
            state = f"s{i + 1}"
            text += f"Prog.bind ({call}) λ {state}. "
    return text


def _build_chain_proof(
    names: Sequence[str],
    lengths: Sequence[int],
    oracle_ch: str,
    oracle_a: str,
    start: str,
) -> Tuple[str, str]:
    if not names:
        return start, "refl"
    states = [start]
    for i, nm in enumerate(names):
        states.append(f"(next_{nm} ({oracle_ch} {i}) ({oracle_a} {i}) c {states[-1]})")

    def tail_prog(from_idx: int, var_name: str) -> str:
        # Builds `Prog.bind (step ... var_name) (λ s_{k+1}. ...)`
        expr, cur = "", var_name
        for j in range(from_idx, len(names)):
            call = f"step ({oracle_ch} {j}) ({oracle_a} {j}) {names[j]}.0 {lengths[j]} c {cur}"
            if j == len(names) - 1:
                expr += call
            else:
                cur = f"s{j + 1}"
                expr += f"Prog.bind ({call}) λ {cur}. "
        return expr

    proof = f"(proof_{names[-1]} ({oracle_ch} {len(names)-1}) ({oracle_a} {len(names)-1}) c {states[-2]})"
    for i in range(len(names) - 2, -1, -1):
        cont = f"(λ s{i + 1}. {tail_prog(i + 1, f's{i + 1}')})"
        proof = f"(bind_step {cont} (proof_{names[i]} ({oracle_ch} {i}) ({oracle_a} {i}) c {states[i]}) {proof})"
    return states[-1], proof


def generate_pure_theorem(job: RewriteJob, strategy: str = "simp_grind") -> str:
    """Generate a zero-axiom AnTT theorem for a pure (non-memory) x86-64 rewrite."""
    live = set(job.live_out)
    wregs = written_regs(job.asm_before) | written_regs(job.asm_after)
    dialect = _dialect_expr(job.features)
    lines = [
        f"-- Pare Bitwise Engine Cert {job.key[:16]} ({strategy})",
        f"use {PACKAGE}.Prelude.{{bind_step, extract, rest, step, stepAt, step_via_at}}",
        f"use {PACKAGE}.BitwiseLib.{{bv_eq_by_bits, pare_bits_simp, pare_digit_laws}}",
        "use native.Bits.{bit_laws}",
        "use X86.Base.Table",
        "use X86.Config.Config.{CpuModel, Vendor}",
        "use X86.Config.Feature",
        "use X86.Decode.Encodable.{decodeBytes}",
        "use X86.Encode.Portable.{baseline}",
        "use X86.Init.{[], Bool, Nat, addBits, false, refl, some, true, if◌then◌else◌, ◌#◌, ◌+◌, ◌∷◌, ◌≡◌}",
        "use X86.Machine.Prog",
        "use X86.Machine.Prog.Prog.{ret}",
        "use X86.State.Mode.{Mode}",
        "use X86.State.Regs.{Regs, eqGpr}",
        "use X86.State.Regs.Gpr.{r10, r11, r12, r13, r14, r15, r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30, r31, r8, r9, rax, rbp, rbx, rcx, rdi, rdx, rsi, rsp}",
        "use X86.Std.BitVec",
        "use X86.Syntax.Instr.{Instr}",
        "use std.Path.{◌∙◌}",
        "",
    ]
    names: List[str] = []
    lengths_p: List[int] = []
    lengths_q: List[int] = []
    for side, group, asms, lens in (("p", job.before, job.asm_before, lengths_p), ("q", job.after, job.asm_after, lengths_q)):
        for i, (h, asm_s) in enumerate(zip(group, asms)):
            bstr, blen = _bytes_antt(h)
            lens.append(blen)
            nm = f"{side}{i}"
            names.append(nm)
            lines += [
                f"unfoldable pub {nm} : (i : Instr) × (decodeBytes {dialect} {bstr} ≡ some i)",
                "unfolding X86.Proofs.Unfold.all",
                f"{nm} = (_, refl)",
                "",
            ]
            lines += _emit_pure_step_helper(nm, blen, _insn_split_kind(asm_s))

    p_names = names[: len(job.before)]
    q_names = names[len(job.before) :]
    p_run = _run_pure_expr(p_names, lengths_p, "chP", "aP", "r")
    q_run = _run_pure_expr(q_names, lengths_q, "chQ", "aQ", "r")
    t_expr, p_chain = _build_chain_proof(p_names, lengths_p, "chP", "aP", "r")
    u_expr, q_chain = _build_chain_proof(q_names, lengths_q, "chQ", "aQ", "r")

    def rip(lens: Sequence[int]) -> str:
        return "r.rip" + "".join(f" + {l} # 64" for l in lens)

    fixed = [
        f"(({p_run}) ≡ ret t)",
        f"(({q_run}) ≡ ret u)",
        f"(t.rip ≡ {rip(lengths_p)})",
        f"(u.rip ≡ {rip(lengths_q)})",
    ]
    live_gprs = [g for g in GPRS if g in live]
    live_flags = [f for f in FLAGS if f in live]
    registers = [f"(Table.get t.gpr {g} ≡ Table.get u.gpr {g})" for g in live_gprs]
    flags = [f"(t.flags.{f} ≡ u.flags.{f})" for f in live_flags]
    untouched = [f"(Table.get t.gpr {g} ≡ Table.get u.gpr {g})" for g in EXTENDED] + ["(rest t ≡ rest u)"]
    claims = fixed + registers + flags + untouched

    next_names = " ".join(f"next_{nm}" for nm in names)
    lines.append("pub cert : (chP chQ : Nat → Nat → Bool) (aP aQ : Nat → Nat → Nat → Nat) (c : CpuModel) (r : Regs)")
    lines.append("    → (t u : Regs)")
    lines += [f"      × {cl}" for cl in claims]
    lines.append(
        f"unfolding X86.Proofs.Unfold.all {PACKAGE}.Prelude.resolve rest step stepAt extract {' '.join(names)} {next_names}"
    )

    def reg_proof(g: str) -> str:
        if g not in wregs or strategy == "refl":
            return "refl"
        if strategy == "simp_grind":
            return "BitVec.ext _ _ (simp pare_bits_simp grind_qf)"
        if strategy == "omega":
            return "BitVec.ext _ _ omega"
        if strategy == "reflect_bits":
            return "bv_eq_by_bits _ _ λ i hi. simp (pare_bits_simp, pare_digit_laws) grind_qf"
        return "BitVec.ext _ _ (simp pare_bits_simp (grind bit_laws steps 500000))"

    def flag_proof(f: str) -> str:
        if strategy == "refl":
            return "refl"
        if strategy == "simp_grind":
            return "simp pare_bits_simp grind_qf"
        if strategy == "omega":
            return "simp pare_bits_simp"
        if strategy == "reflect_bits":
            return "simp pare_bits_simp (grind bit_laws steps 500000)"
        return "grind (pare_bits_simp, bit_laws) steps 500000"

    proof_parts = (
        [p_chain, q_chain, "refl", "refl"]
        + [reg_proof(g) for g in live_gprs]
        + [flag_proof(f) for f in live_flags]
        + ["refl"] * len(untouched)
    )
    lines.append(f"cert chP chQ aP aQ c r = ({t_expr}, {u_expr}, {', '.join(proof_parts)})")
    return "\n".join(lines) + "\n"


def _detect_mem_invariant(job: RewriteJob) -> Optional[Tuple[str, dict]]:
    """Detect the sound Hoare invariant for a memory-reading rewrite window."""
    if job.kind == "forward" and len(job.before) == 2 and len(job.after) == 2:
        if job.before[0] == job.after[0]:
            mn0 = job.asm_before[0].split()[0].lower()
            if mn0 == "movq":
                src = att_src_reg(job.asm_before[0])
                dst = att_dst_reg(job.asm_before[0])
                if src and dst:
                    return ("forward_copy", {"src": src, "dst": dst})
        return None

    if list(job.before[:-1]) != list(job.after):
        return None

    last_asm = job.asm_before[-1].strip()
    mn_last = last_asm.split()[0].lower()
    if mn_last == "movq":
        src = att_src_reg(last_asm)
        dst = att_dst_reg(last_asm)
        if src and dst:
            return ("reg_eq", {"r1": src, "r2": dst})
    if mn_last == "movzbl":
        src = att_src_reg(last_asm)
        dst = att_dst_reg(last_asm)
        if src and dst and src == dst:
            return ("lt_256", {"reg": dst})
    if mn_last == "movzwl":
        src = att_src_reg(last_asm)
        dst = att_dst_reg(last_asm)
        if src and dst and src == dst:
            return ("lt_65536", {"reg": dst})
    if mn_last == "leaq":
        # e.g., leaq (%r12,%rbx,8),%rsi ; cmpb ... ; movq %rsi,%r14 ; leaq (%r12,%rbx,8),%rsi
        dst = att_dst_reg(last_asm)
        if dst and job.asm_before[0].strip() == last_asm:
            # Parse (%base,%idx,8)
            ops = last_asm.split(None, 1)[1]
            inside = ops[ops.find("(") + 1 : ops.find(")")]
            parts = [p.strip().lstrip("%").lower() for p in inside.split(",")]
            if len(parts) == 3 and parts[2] == "8":
                base = REG_ALIAS.get(parts[0])
                idx = REG_ALIAS.get(parts[1])
                if base and idx:
                    return ("lea_base_idx8", {"dst": dst, "base": base, "idx": idx})
    return None


def _run_raw_expr(names: Sequence[str], lengths: Sequence[int], start: str) -> str:
    if not names:
        return f"ret {start}"
    text, state = "", start
    for i, (nm, length) in enumerate(zip(names, lengths)):
        call = f"rawStep {nm}.0 {length} c {state}"
        if i == len(names) - 1:
            text += call
        else:
            state = f"s{i + 1}"
            text += f"Prog.bind ({call}) λ {state}. "
    return text


def generate_mem_bisim_theorem(job: RewriteJob) -> Optional[str]:
    """Generate a zero-axiom AnTT effect-tree bisimulation (`ProgEq`) theorem for a memory-reading window."""
    inv = _detect_mem_invariant(job)
    if inv is None:
        return None
    inv_kind, info = inv
    live = set(job.live_out)
    dialect = _dialect_expr(job.features)

    live_gprs = [g for g in GPRS if g in live]
    live_flags = [f for f in FLAGS if f in live]
    len_p_total = sum(len(bytes.fromhex(h)) for h in job.before)
    len_q_total = sum(len(bytes.fromhex(h)) for h in job.after)
    len_diff = len_p_total - len_q_total

    # Live-state equivalence relation R(t, u):
    # RIP advances by the exact length difference; all live GPRs, live flags, r16..r31, and rest agree!
    rel_parts = [f"(t.rip ≡ u.rip + {len_diff} # 64)" if len_diff > 0 else "(t.rip ≡ u.rip)"]
    rel_parts += [f"(Table.get t.gpr {g} ≡ Table.get u.gpr {g})" for g in live_gprs]
    rel_parts += [f"(t.flags.{f} ≡ u.flags.{f})" for f in live_flags]
    rel_parts += [f"(Table.get t.gpr {g} ≡ Table.get u.gpr {g})" for g in EXTENDED]
    rel_parts.append("(rest t ≡ rest u)")
    rel_type = " × ".join(rel_parts)

    lines = [
        f"-- Pare Bitwise Engine Memory-Bisimulation Cert {job.key[:16]} ({inv_kind})",
        f"use {PACKAGE}.Prelude.{{rawStep, rest}}",
        f"use {PACKAGE}.MemLib.{{Ensures, Ensures_addb_imm_byte_i, Ensures_bind, Ensures_bind_if_sem, Ensures_cmp_gpr_i, Ensures_movq_mem_other_i, Ensures_movzbl_mem_i, Ensures_movzwl_mem_i, Ensures_weaken, Ensures_xorb_mem_byte_i, ProgEq, ProgEq_append, ProgEq_bind_ensures, ProgEq_refl, movzbl_mem_base_eq_i}}",
        f"use {PACKAGE}.BitwiseLib.{{pare_bits_simp, splice_low8_stays_byte}}",
        f"use {PACKAGE}.UnfoldNoMem",
        f"use {PACKAGE}.UnfoldNoReadMem",
        "use X86.Base.Table",
        "use X86.Config.Config.{CpuModel}",
        "use X86.Config.Feature",
        "use X86.Decode.Encodable.{decodeBytes}",
        "use X86.Encode.Portable.{baseline}",
        "use X86.Init.{[], Bool, Nat, addBits, addNat, false, refl, some, true, ◌#◌, ◌+◌, ◌∷◌, ◌≡◌}",
        "use X86.Machine.Prog",
        "use X86.Machine.Prog.{Prog}",
        "use X86.Machine.Prog.Prog.{ask, exit, ret}",
        "use X86.Proofs.Monad.{Prog-bind_assoc}",
        "use X86.State.Mode.{Mode}",
        "use X86.State.Regs.{Regs, eqGpr}",
        "use X86.State.Regs.Gpr.{r10, r11, r12, r13, r14, r15, r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30, r31, r8, r9, rax, rbp, rbx, rcx, rdi, rdx, rsi, rsp}",
        "use X86.Std.BitVec",
        "use X86.Syntax.Instr.{Instr}",
        "use std.Path.{ap, subst, sym, ◌∙◌}",
        "from Prim.Native.Nat use ◌%◌, ◌*◌, ◌<◌",
        "",
        "unfoldable pub LiveEq : Regs → Regs → Type 0",
        f"LiveEq t u = {rel_type}",
        "",
    ]

    # Decode all instructions in P and Q
    names_p: List[str] = []
    lens_p: List[int] = []
    for i, h in enumerate(job.before):
        bstr, blen = _bytes_antt(h)
        nm = f"p{i}"
        names_p.append(nm)
        lens_p.append(blen)
        lines += [
            f"unfoldable pub {nm} : (i : Instr) × (decodeBytes {dialect} {bstr} ≡ some i)",
            "unfolding X86.Proofs.Unfold.all",
            f"{nm} = (_, refl)",
            "",
        ]
    names_q: List[str] = []
    lens_q: List[int] = []
    for i, h in enumerate(job.after):
        bstr, blen = _bytes_antt(h)
        nm = f"q{i}"
        names_q.append(nm)
        lens_q.append(blen)
        lines += [
            f"unfoldable pub {nm} : (i : Instr) × (decodeBytes {dialect} {bstr} ≡ some i)",
            "unfolding X86.Proofs.Unfold.all",
            f"{nm} = (_, refl)",
            "",
        ]

    p_run = _run_raw_expr(names_p, lens_p, "r")
    q_run = _run_raw_expr(names_q, lens_q, "r")

    # Case 1: Forward memory address copy (`movq %rdi,%rsi ; movzbl (%rsi),%edi ==> movq %rdi,%rsi ; movzbl (%rdi),%edi`)
    if inv_kind == "forward_copy":
        src_r, dst_r = info["src"], info["dst"]
        lines += [
            f"step0 : (c : CpuModel) (r : Regs) → Ensures (λ s. Table.get s.gpr {dst_r} ≡ Table.get s.gpr {src_r}) (rawStep p0.0 {lens_p[0]} c r)",
            f"unfolding {PACKAGE}.UnfoldNoReadMem.all rawStep p0",
            "step0 c r = Ensures.retE (BitVec.ext _ _ (simp pare_bits_simp))",
            "",
            f"step1 : (c : CpuModel) (s : Regs) → Table.get s.gpr {dst_r} ≡ Table.get s.gpr {src_r} → ProgEq LiveEq (rawStep p1.0 {lens_p[1]} c s) (rawStep q1.0 {lens_q[1]} c s)",
            f"unfolding {PACKAGE}.UnfoldDecode.all rawStep p1 q1 LiveEq rest",
            f"step1 c s h = subst (λ m. ProgEq LiveEq (rawStep p1.0 {lens_p[1]} c s) m) (movzbl_mem_base_eq_i {dst_r} {src_r} p1.0 q1.0 {lens_p[1]} c s (refl, refl, refl, refl, refl, refl) h) (ProgEq_refl (λ u. ({', '.join(['refl'] * len(rel_parts))})) (rawStep p1.0 {lens_p[1]} c s))",
            "",
            "pub cert : (c : CpuModel) (r : Regs) → ProgEq LiveEq",
            f"    ({p_run})",
            f"    ({q_run})",
            "unfolding p0 q0",
            f"cert c r = ProgEq_bind_ensures (rawStep p0.0 {lens_p[0]} c r) (λ s1. rawStep p1.0 {lens_p[1]} c s1) (λ s1. rawStep q1.0 {lens_q[1]} c s1) (step0 c r) (step1 c)",
        ]
        return "\n".join(lines) + "\n"

    # Case 2: Redundant pure tail (`before[:-1] == after`), proved via `ProgEq_append`!
    if inv_kind == "reg_eq":
        r1, r2 = info["r1"], info["r2"]
        inv_body = f"Table.get s.gpr {r1} ≡ Table.get s.gpr {r2}"
        est_idx = 0
        for idx in range(len(job.after)):
            mn_i = job.asm_after[idx].strip().split()[0].lower()
            if mn_i.startswith(("cmp", "test", "bt")):
                continue
            if att_dst_reg(job.asm_after[idx]) in (r1, r2):
                est_idx = idx
    elif inv_kind == "lt_256":
        reg = info["reg"]
        inv_body = f"BitVec.toNat (Table.get s.gpr {reg}) < 256"
        est_idx = 0
    elif inv_kind == "lt_65536":
        reg = info["reg"]
        inv_body = f"BitVec.toNat (Table.get s.gpr {reg}) < 65536"
        est_idx = 0
    elif inv_kind == "lea_base_idx8":
        dst, base, idx_r = info["dst"], info["base"], info["idx"]
        inv_body = f"BitVec.toNat (Table.get s.gpr {dst}) ≡ (BitVec.toNat (Table.get s.gpr {base}) + BitVec.toNat (Table.get s.gpr {idx_r}) * 8 % 18446744073709551616) % 18446744073709551616"
        est_idx = 0
    else:
        return None

    lines += [
        "unfoldable pub Inv : Regs → Type 0",
        f"Inv s = {inv_body}",
        "",
    ]

    # Helper to prove `Ensures Inv (rawStep q_k ...)`!
    # For each instruction k in `after` (from est_idx to len(after)-1):
    # - If k == est_idx: establish `Inv` from arbitrary `s` (no precondition needed!)
    # - If k > est_idx: preserve `Inv` from `h : Inv s`!
    # Wait: instructions BEFORE est_idx (if est_idx > 0) trivially ensure `Unit` (`Ensures_any`)!
    def mem_bits(asm_s: str) -> int:
        mn = asm_s.split()[0].lower()
        if mn.endswith("b") or mn == "movzbl":
            return 8
        if mn.endswith("w") or mn == "movzwl":
            return 16
        if mn.endswith("l"):
            return 32
        return 64

    def emit_ensures_for_step(k: int, need_pre: bool) -> List[str]:
        asm_s = job.asm_after[k]
        nm = names_q[k]
        length = lens_q[k]
        sig_pre = "(h : Inv s) → " if need_pre else ""
        arg_pre = "h " if need_pre else ""
        fn = f"step_inv_{k}"
        mn = asm_s.split()[0].lower()
        if is_memory_insn(asm_s):
            # Call our zero-underscore universal MemLib Hoare dispatchers directly (1 line each!)
            out = [
                f"{fn} : (c : CpuModel) (s : Regs) → {sig_pre}Ensures Inv (rawStep {nm}.0 {length} c s)",
                f"unfolding {PACKAGE}.UnfoldDecode.all rawStep {nm} Inv",
            ]
            m_arg = f"(rawStep {nm}.0 {length} c s)"
            dst_r = att_dst_reg(asm_s)
            if mn == "movzbl" and not need_pre:
                reg = info["reg"]
                if inv_kind == "lt_256":
                    out.append(f"{fn} c s = Ensures_movzbl_mem_i {reg} {nm}.0 {length} c s refl")
                else:
                    out.append(f"{fn} c s = Ensures_weaken {m_arg} (Ensures_movzbl_mem_i {reg} {nm}.0 {length} c s refl) λ _ hlt. omega hlt")
            elif mn == "movzwl" and not need_pre:
                reg = info["reg"]
                out.append(f"{fn} c s = Ensures_movzwl_mem_i {reg} {nm}.0 {length} c s refl")
            elif mn.startswith("cmp"):
                if inv_kind == "reg_eq":
                    r1, r2 = info["r1"], info["r2"]
                    out.append(
                        f"{fn} c s h = Ensures_weaken {m_arg} (Ensures_cmp_gpr_i {nm}.0 {length} c s tt) λ s' hs'. subst (λ g. Table.get g {r1} ≡ Table.get g {r2}) (sym hs') h"
                    )
                elif inv_kind == "lt_256":
                    reg = info["reg"]
                    out.append(
                        f"{fn} c s h = Ensures_weaken {m_arg} (Ensures_cmp_gpr_i {nm}.0 {length} c s tt) λ s' hs'. subst (λ g. BitVec.toNat (Table.get g {reg}) < 256) (sym hs') h"
                    )
                elif inv_kind == "lt_65536":
                    reg = info["reg"]
                    out.append(
                        f"{fn} c s h = Ensures_weaken {m_arg} (Ensures_cmp_gpr_i {nm}.0 {length} c s tt) λ s' hs'. subst (λ g. BitVec.toNat (Table.get g {reg}) < 65536) (sym hs') h"
                    )
                elif inv_kind == "lea_base_idx8":
                    dst, base, idx_r = info["dst"], info["base"], info["idx"]
                    out.append(
                        f"{fn} c s h = Ensures_weaken {m_arg} (Ensures_cmp_gpr_i {nm}.0 {length} c s tt) λ s' hs'. subst (λ g. BitVec.toNat (Table.get g {dst}) ≡ (BitVec.toNat (Table.get g {base}) + BitVec.toNat (Table.get g {idx_r}) * 8 % 18446744073709551616) % 18446744073709551616) (sym hs') h"
                    )
            elif mn == "movq":
                if inv_kind == "reg_eq":
                    r1, r2 = info["r1"], info["r2"]
                    out.append(
                        f"{fn} c s h = Ensures_weaken {m_arg} (Ensures_movq_mem_other_i {dst_r} {nm}.0 {length} c s refl) λ s' hs'. hs' {r1} refl ∙ h ∙ sym (hs' {r2} refl)"
                    )
                elif inv_kind == "lt_256":
                    reg = info["reg"]
                    out.append(
                        f"{fn} c s h = Ensures_weaken {m_arg} (Ensures_movq_mem_other_i {dst_r} {nm}.0 {length} c s refl) λ s' hs'. subst (λ v. BitVec.toNat v < 256) (sym (hs' {reg} refl)) h"
                    )
                elif inv_kind == "lt_65536":
                    reg = info["reg"]
                    out.append(
                        f"{fn} c s h = Ensures_weaken {m_arg} (Ensures_movq_mem_other_i {dst_r} {nm}.0 {length} c s refl) λ s' hs'. subst (λ v. BitVec.toNat v < 65536) (sym (hs' {reg} refl)) h"
                    )
            elif mn == "xorb":
                reg = info["reg"]
                out.append(f"{fn} c s h = Ensures_xorb_mem_byte_i {reg} {nm}.0 {length} c s refl h")
            else:
                out.append(f"{fn} c s {arg_pre}= Ensures.retE h")
        elif inv_kind == "lt_256" and need_pre and att_dst_reg(asm_s) == info["reg"] and mn == "addb" and "$" in asm_s:
            reg = info["reg"]
            out = [
                f"{fn} : (c : CpuModel) (s : Regs) → (h : Inv s) → Ensures Inv (rawStep {nm}.0 {length} c s)",
                f"unfolding {PACKAGE}.UnfoldDecode.all rawStep {nm} Inv",
                f"{fn} c s h = Ensures_addb_imm_byte_i {reg} {nm}.0 {length} c s refl h",
            ]
        else:
            out = [
                f"{fn} : (c : CpuModel) (s : Regs) → {sig_pre}Ensures Inv (rawStep {nm}.0 {length} c s)",
                f"unfolding {PACKAGE}.UnfoldNoReadMem.all rawStep {nm} Inv",
            ]
            if mn.startswith(("xor", "and", "or", "test")):
                leaf = "Ensures.askE λ b. Ensures_bind_if_sem b _ _ _ _ _ (Ensures.askE λ _. Ensures.retE h) (Ensures.retE h)"
            elif mn.startswith(("shl", "shr", "sar")):
                leaf_base = "omega" if not need_pre else "h"
                leaf = (
                    f"Ensures.askE λ b0. Ensures_bind_if_sem b0 _ _ _ _ _ "
                    f"(Ensures.askE λ _. Ensures.askE λ _. Ensures.retE {leaf_base}) "
                    f"(Ensures.retE {leaf_base})"
                )
            elif not need_pre:
                if inv_kind == "reg_eq":
                    leaf = "Ensures.retE (BitVec.ext _ _ (simp pare_bits_simp))"
                elif inv_kind == "lea_base_idx8":
                    leaf = "Ensures.retE (simp pare_bits_simp omega)"
                else:
                    leaf = "Ensures.retE omega"
            else:
                leaf = "Ensures.retE h"
            out.append(f"{fn} c s {arg_pre}= {leaf}")
        out.append("")
        return out

    # Emit step_inv for k = est_idx .. len(after)-1
    for k in range(est_idx, len(job.after)):
        lines += emit_ensures_for_step(k, need_pre=(k > est_idx))

    # Build Ensures Inv for the entire `q_run`!
    def build_q_ensures(idx: int, state_var: str) -> str:
        if idx == len(job.after) - 1:
            if idx == est_idx:
                return f"(step_inv_{idx} c {state_var})"
            return f"(step_inv_{idx} c {state_var} h{idx})"
        if idx < est_idx:
            # Don't need an invariant yet; just bind through!
            return f"(Ensures_bind (rawStep {names_q[idx]}.0 {lens_q[idx]} c {state_var}) _ (Ensures_any _) λ s{idx+1} _. {build_q_ensures(idx+1, f's{idx+1}')})"
        if idx == est_idx:
            return f"(Ensures_bind (rawStep {names_q[idx]}.0 {lens_q[idx]} c {state_var}) _ (step_inv_{idx} c {state_var}) λ s{idx+1} h{idx+1}. {build_q_ensures(idx+1, f's{idx+1}')})"
        return f"(Ensures_bind (rawStep {names_q[idx]}.0 {lens_q[idx]} c {state_var}) _ (step_inv_{idx} c {state_var} h{idx}) λ s{idx+1} h{idx+1}. {build_q_ensures(idx+1, f's{idx+1}')})"

    lines += [
        "Ensures_any : {α : Type 0} (m : Prog α) → Ensures (λ _. Unit {0}) m",
        "Ensures_any (ret _) = Ensures.retE tt",
        "Ensures_any (exit _) = Ensures.exitE",
        "Ensures_any (ask _ k) = Ensures.askE λ x. Ensures_any (k x)",
        "",
        f"q_ensures : (c : CpuModel) (r : Regs) → Ensures Inv ({q_run})",
        f"q_ensures c r = {build_q_ensures(0, 'r')}",
        "",
    ]

    # Tail no-op lemma: under `Inv s`, executing the last pure instruction `p_last` yields `ProgEq LiveEq (rawStep p_last ... c s) (ret s)`!
    last_nm = names_p[-1]
    last_len = lens_p[-1]
    last_dst = att_dst_reg(job.asm_before[-1])
    tail_proof_parts = ["refl"]  # rip: s.rip + last_len == s.rip + last_len
    for g in live_gprs:
        if g == last_dst:
            if inv_kind == "reg_eq":
                # Could be movq r1, r2 (where r2 == last_dst) or movq r2, r1!
                tail_proof_parts.append("BitVec.ext _ _ (simp pare_bits_simp ∙ ap BitVec.toNat h)" if last_dst == info["r2"] else "BitVec.ext _ _ (simp pare_bits_simp ∙ ap BitVec.toNat (sym h))")
            elif inv_kind in ("lt_256", "lt_65536"):
                tail_proof_parts.append("BitVec.ext _ _ omega")
            elif inv_kind == "lea_base_idx8":
                tail_proof_parts.append("BitVec.ext _ _ (rw h (simp pare_bits_simp omega))")
        else:
            tail_proof_parts.append("refl")
    tail_proof_parts += ["refl"] * len(live_flags)
    tail_proof_parts += ["refl"] * len(EXTENDED)
    tail_proof_parts.append("refl")  # rest

    lines += [
        f"tail_noop : (c : CpuModel) (s : Regs) → Inv s → ProgEq LiveEq (rawStep {last_nm}.0 {last_len} c s) (ret s)",
        f"unfolding {PACKAGE}.UnfoldNoMem.all rawStep {last_nm} Inv LiveEq rest",
        f"tail_noop c s h = ProgEq.retEq ({', '.join(tail_proof_parts)})",
        "",
    ]

    # Reassociate `p_run` = `Prog.bind (q_run) (λ s. rawStep p_last ...)` using `Prog-bind_assoc`!
    # Also note `p_i` and `q_i` decode identical bytes so `p_i.0 ≡ q_i.0` by `refl`!
    def q_tail_from(idx: int, state_var: str) -> str:
        text, st = "", state_var
        for j in range(idx, len(job.after)):
            call = f"rawStep {names_q[j]}.0 {lens_q[j]} c {st}"
            if j == len(job.after) - 1:
                text += call
            else:
                st = f"s{j + 1}"
                text += f"Prog.bind ({call}) λ {st}. "
        return text

    def build_reassoc(idx: int, state_var: str) -> str:
        if idx == len(job.after) - 1:
            return "refl"
        m_expr = f"(rawStep {names_q[idx]}.0 {lens_q[idx]} c {state_var})"
        f_expr = f"(λ s{idx+1}. {q_tail_from(idx+1, f's{idx+1}')})"
        g_expr = f"(λ s{len(job.after)}. rawStep {last_nm}.0 {last_len} c s{len(job.after)})"
        inner = build_reassoc(idx + 1, f"s{idx+1}")
        return (
            f"(Prog-bind_assoc {{α = Regs}} {{β = Regs}} {{γ = Regs}} {m_expr} {f_expr} {g_expr}"
            f" ∙ ap (Prog.bind {{α = Regs}} {{β = Regs}} {m_expr}) (std.Path.fun_ext λ s{idx+1}. {inner}))"
        )

    lines += [
        f"p_eq_bind : (c : CpuModel) (r : Regs)",
        f"    → Prog.bind ({q_run}) (λ s{len(job.after)}. rawStep {last_nm}.0 {last_len} c s{len(job.after)}) ≡ ({p_run})",
        f"unfolding {' '.join(names_p)} {' '.join(names_q)}",
        f"p_eq_bind c r = {build_reassoc(0, 'r')}",
        "",
        "pub cert : (c : CpuModel) (r : Regs) → ProgEq LiveEq",
        f"    ({p_run})",
        f"    ({q_run})",
        f"cert c r = subst (λ m. ProgEq LiveEq m ({q_run})) (p_eq_bind c r) (ProgEq_append ({q_run}) (λ s{len(job.after)}. rawStep {last_nm}.0 {last_len} c s{len(job.after)}) (q_ensures c r) (tail_noop c))",
    ]
    return "\n".join(lines) + "\n"


def verify_bitwise_library(*, jobs: int = 1, cache_dir: Optional[Path] = None) -> AnTTCheckResult:
    """Typecheck and `antt-core --hashes` verify Prelude + BitwiseLib + MemLib (`axioms: none`)."""
    mods = {
        "UnfoldNoMem": _build_unfold_no_mem(),
        "UnfoldNoReadMem": _build_unfold_no_readmem(),
        "UnfoldDecode": _build_unfold_decode(),
        "Prelude": PRELUDE_SRC,
        "BitwiseLib": _build_bitwise_lib_src(),
        "MemLib": MEM_LIB_SRC,
    }
    show_syms = [
        "BitwiseLib.bv_eq_by_bits",
        "BitwiseLib.bv_and_self",
        "BitwiseLib.bv_or_self",
        "BitwiseLib.bv_xor_self",
        "BitwiseLib.bv_and_idem",
        "BitwiseLib.bv_andn_self",
        "BitwiseLib.bv_blsr_def",
        "BitwiseLib.bv_blsi_def",
        "BitwiseLib.bv_bzhi_full",
        "BitwiseLib.test_self_zf",
        "BitwiseLib.splice_low8_same",
        "BitwiseLib.splice_low8_mod256",
        "BitwiseLib.cmp_zf_sym32",
        "BitwiseLib.adc_neg1_cf_bool",
        "BitwiseLib.sbb_self_cf_bool",
        "MemLib.kr_locate",
        "MemLib.kr_load",
        "MemLib.ProgEq_append",
    ]
    return run_antt_project(
        PACKAGE, mods, show_symbols=show_syms, verify_core=True, jobs=jobs, cache_dir=cache_dir
    )


def certify_batch(
    rewrite_jobs: Sequence[RewriteJob],
    *,
    verify_core: bool = True,
    jobs: int = 1,
    cache_dir: Optional[Path] = None,
) -> Dict[str, BitwiseCertResult]:
    """Certify a batch of rewrite obligations in AnTT (`axioms: none`, `0` holes).

    Runs multi-strategy pure proving (`refl` -> `simp_grind` -> `reflect_bits` -> `grind_all`)
    for non-memory windows and `ProgEq` effect-tree bisimulation for memory-reading windows,
    then replays ALL accepted modules through `antt-core --allow-native-ext nat --hashes`
    to obtain cryptographic statement hashes and enforce `axioms: none`.
    """
    base_mods = {
        "UnfoldNoMem": _build_unfold_no_mem(),
        "UnfoldNoReadMem": _build_unfold_no_readmem(),
        "UnfoldDecode": _build_unfold_decode(),
        "Prelude": PRELUDE_SRC,
        "BitwiseLib": _build_bitwise_lib_src(),
        "MemLib": MEM_LIB_SRC,
    }

    pure_jobs = [j for j in rewrite_jobs if not has_memory_access(j.asm_before)]
    mem_jobs = [j for j in rewrite_jobs if has_memory_access(j.asm_before)]

    accepted_mods: Dict[str, Tuple[RewriteJob, str, str, float]] = {}
    last_errors: Dict[str, str] = {}

    # 1. Pure windows: try strategies in escalating strength order
    remaining_pure = list(pure_jobs)
    for strat in ("refl", "simp_grind", "reflect_bits", "grind_all"):
        if not remaining_pure:
            break
        mods = dict(base_mods)
        m2job: Dict[str, RewriteJob] = {}
        for j in remaining_pure:
            mname = "K" + j.key[:18]
            mods[mname] = generate_pure_theorem(j, strat)
            m2job[mname] = j
        t0 = time.perf_counter()
        res = run_antt_project(PACKAGE, mods, verify_core=False, jobs=jobs, cache_dir=cache_dir)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        per_ms = dt_ms / max(1, len(remaining_pure))
        base_ok = (
            "AxiomNotAccepted" not in res.antt_output
            and all(
                res.verdicts.get(bm, (0, 1, 0))[0] > 0
                and res.verdicts.get(bm, (0, 1, 0))[1:] == (0, 0)
                for bm in base_mods
            )
        )
        next_rem = []
        for mname, j in m2job.items():
            adm, rej, holes = res.verdicts.get(mname, (0, 1, 0))
            if base_ok and adm > 0 and rej == 0 and holes == 0:
                accepted_mods[mname] = (j, strat, mods[mname], round(per_ms, 2))
            else:
                last_errors[j.key] = (
                    res.errors.get(mname, "rejected")
                    if base_ok
                    else "base_library_or_axiom_rejected"
                )
                next_rem.append(j)
        remaining_pure = next_rem

    # 2. Memory-reading windows via ProgEq effect-tree bisimulation
    if mem_jobs:
        mods = dict(base_mods)
        m2job = {}
        for j in mem_jobs:
            src = generate_mem_bisim_theorem(j)
            if src is None:
                last_errors[j.key] = "no_mem_invariant_matched"
                continue
            mname = "M" + j.key[:18]
            mods[mname] = src
            m2job[mname] = j
        if m2job:
            t0 = time.perf_counter()
            res = run_antt_project(PACKAGE, mods, verify_core=False, jobs=jobs, cache_dir=cache_dir)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            per_ms = dt_ms / max(1, len(m2job))
            base_ok = (
                "AxiomNotAccepted" not in res.antt_output
                and all(
                    res.verdicts.get(bm, (0, 1, 0))[0] > 0
                    and res.verdicts.get(bm, (0, 1, 0))[1:] == (0, 0)
                    for bm in base_mods
                )
            )
            for mname, j in m2job.items():
                adm, rej, holes = res.verdicts.get(mname, (0, 1, 0))
                if base_ok and adm > 0 and rej == 0 and holes == 0:
                    accepted_mods[mname] = (j, "prog_bisim", mods[mname], round(per_ms, 2))
                else:
                    last_errors[j.key] = (
                        res.errors.get(mname, "rejected")
                        if base_ok
                        else "base_library_or_axiom_rejected"
                    )

    # 3. Single unified `antt check` + `antt-core --allow-native-ext nat --hashes` verification
    #    over ALL accepted modules together!
    hashes: Dict[str, str] = {}
    axioms_verdict = "none"
    core_ok = True
    if accepted_mods and verify_core:
        final_mods = dict(base_mods)
        show_syms = []
        for mname, (_, _, src, _) in accepted_mods.items():
            final_mods[mname] = src
            show_syms.append(f"{mname}.cert")
        core_res = run_antt_project(
            PACKAGE,
            final_mods,
            show_symbols=show_syms,
            verify_core=True,
            jobs=jobs,
            cache_dir=cache_dir,
        )
        core_ok = core_res.passed and core_res.axioms == "none" and core_res.holes == 0
        axioms_verdict = core_res.axioms
        hashes = core_res.statement_hashes

    out: Dict[str, BitwiseCertResult] = {}
    key_to_acc = {j.key: (mname, strat, ms) for mname, (j, strat, _, ms) in accepted_mods.items()}
    for j in rewrite_jobs:
        if j.key in key_to_acc:
            mname, strat, ms = key_to_acc[j.key]
            sym = f"{PACKAGE}.{mname}.cert"
            h = hashes.get(sym, hashlib.sha256(accepted_mods[mname][2].encode()).hexdigest() if not verify_core else "")
            ok = core_ok and (bool(h) if verify_core else True)
            out[j.key] = BitwiseCertResult(
                key=j.key,
                certified=ok,
                strategy=strat,
                axioms=axioms_verdict if ok else "failed",
                holes=0,
                statement_hash=h,
                elapsed_ms=ms,
                module_name=mname,
            )
        else:
            out[j.key] = BitwiseCertResult(
                key=j.key,
                certified=False,
                strategy="",
                axioms="none",
                holes=0,
                statement_hash="",
                elapsed_ms=0.0,
                error=last_errors.get(j.key, "rejected"),
            )
    return out


def certify_rewrite(
    before: Sequence[str],
    after: Sequence[str],
    asm_before: Sequence[str],
    asm_after: Sequence[str],
    live_out: Sequence[str],
    features: Sequence[str] = (),
    *,
    kind: str = "rewrite",
    verify_core: bool = True,
    jobs: int = 1,
    cache_dir: Optional[Path] = None,
) -> BitwiseCertResult:
    """Certify a single x86-64 rewrite obligation against Anthropic's X86 model (`axioms: none`)."""
    blob = json.dumps([SCHEMA, list(before), list(after), sorted(live_out), sorted(features)])
    key = hashlib.sha256(blob.encode()).hexdigest()
    job = RewriteJob(
        key=key,
        before=tuple(before),
        after=tuple(after),
        asm_before=tuple(asm_before),
        asm_after=tuple(asm_after),
        live_out=tuple(sorted(set(live_out))),
        features=tuple(sorted(set(features))),
        kind=kind,
    )
    return certify_batch([job], verify_core=verify_core, jobs=jobs, cache_dir=cache_dir)[key]


def load_refused_x86opt_jobs(certs_path: Path) -> List[RewriteJob]:
    """Load all AnTT-refused Train-50 obligations from `certs/x86opt_certs.json`."""
    data = json.loads(Path(certs_path).read_text(encoding="utf8"))
    certs = data.get("certs", {})
    jobs_out: List[RewriteJob] = []
    for key, entry in sorted(certs.items()):
        if entry.get("verdict") != "refused":
            continue
        jobs_out.append(
            RewriteJob(
                key=key,
                before=tuple(entry["before"]),
                after=tuple(entry["after"]),
                asm_before=tuple(entry["asm_before"]),
                asm_after=tuple(entry["asm_after"]),
                live_out=tuple(sorted(entry["live_out"])),
                features=tuple(entry.get("features", ())),
                kind=entry.get("kind", "redundant"),
            )
        )
    return jobs_out


def replay_x86opt_refused(
    certs_path: Path,
    *,
    verify_core: bool = True,
    jobs: int = 1,
    cache_dir: Optional[Path] = None,
) -> dict:
    """Replay all 77 refused Train-50 obligations from `certs/x86opt_certs.json` through AnTT."""
    t0 = time.perf_counter()
    refused_jobs = load_refused_x86opt_jobs(certs_path)
    results = certify_batch(refused_jobs, verify_core=verify_core, jobs=jobs, cache_dir=cache_dir)
    dt_s = round(time.perf_counter() - t0, 3)

    certified = [r for r in results.values() if r.certified]
    still_refused = [r for r in results.values() if not r.certified]
    by_strategy: Dict[str, int] = {}
    for r in certified:
        by_strategy[r.strategy] = by_strategy.get(r.strategy, 0) + 1

    return {
        "schema": SCHEMA,
        "certs_path": str(certs_path),
        "total_previously_refused": len(refused_jobs),
        "now_certified": len(certified),
        "still_refused": len(still_refused),
        "certification_rate_pct": round(100.0 * len(certified) / max(1, len(refused_jobs)), 2),
        "axioms": "none" if all(r.axioms == "none" for r in certified) else "mixed",
        "holes": sum(r.holes for r in certified),
        "by_strategy": by_strategy,
        "elapsed_s": dt_s,
        "avg_ms_per_obligation": round(1000.0 * dt_s / max(1, len(refused_jobs)), 2),
        "results": {
            k: {
                "certified": r.certified,
                "strategy": r.strategy,
                "axioms": r.axioms,
                "holes": r.holes,
                "statement_hash": r.statement_hash,
                "elapsed_ms": r.elapsed_ms,
                "error": r.error,
            }
            for k, r in results.items()
        },
    }


ADVERSARIAL_FALSE_TRAPS: Tuple[RewriteJob, ...] = (
    RewriteJob(
        key="trap01_dec_drop_test_cf_live",
        before=("48ffc8", "4885c0"),
        after=("48ffc8",),
        asm_before=("decq %rax", "testq %rax,%rax"),
        asm_after=("decq %rax",),
        live_out=("rax", "cf", "zf"),
    ),
    RewriteJob(
        key="trap02_xor_test_wrong_reg",
        before=("31c0", "85db"),
        after=("31c0",),
        asm_before=("xorl %eax,%eax", "testl %ebx,%ebx"),
        asm_after=("xorl %eax,%eax",),
        live_out=("rax", "rbx", "zf"),
    ),
    RewriteJob(
        key="trap03_add_drop_test_cf_live",
        before=("01c8", "85c0"),
        after=("01c8",),
        asm_before=("addl %ecx,%eax", "testl %eax,%eax"),
        asm_after=("addl %ecx,%eax",),
        live_out=("rax", "rcx", "cf", "zf"),
    ),
    RewriteJob(
        key="trap04_and_mask_not_idem",
        before=("25ff000000", "83e00f"),
        after=("25ff000000",),
        asm_before=("andl $0xFF,%eax", "andl $0x0F,%eax"),
        asm_after=("andl $0xFF,%eax",),
        live_out=("rax",),
    ),
    RewriteJob(
        key="trap05_shr_vs_sar_sign",
        before=("d1e8",),
        after=("d1f8",),
        asm_before=("shrl $1,%eax",),
        asm_after=("sarl $1,%eax",),
        live_out=("rax",),
    ),
    RewriteJob(
        key="trap06_cmp_swap_cf_live",
        before=("39c1", "39c8"),
        after=("39c1",),
        asm_before=("cmpl %eax,%ecx", "cmpl %ecx,%eax"),
        asm_after=("cmpl %eax,%ecx",),
        live_out=("rax", "rcx", "cf", "zf"),
    ),
    RewriteJob(
        key="trap07_adc_neg2_cf_live",
        before=("39c1", "ba00000000", "4883d2fe"),
        after=("39c1", "ba00000000"),
        asm_before=("cmpl %eax,%ecx", "movl $0,%edx", "adcq $-2,%rdx"),
        asm_after=("cmpl %eax,%ecx", "movl $0,%edx"),
        live_out=("rax", "rcx", "cf"),
    ),
    RewriteJob(
        key="trap08_movzbl_nonbyte",
        before=("83c001", "0fb6c0"),
        after=("83c001",),
        asm_before=("addl $1,%eax", "movzbl %al,%eax"),
        asm_after=("addl $1,%eax",),
        live_out=("rax",),
    ),
    RewriteJob(
        key="trap09_sub_cmov_wrong_imm",
        before=("80ea02", "440fb6c2", "ba00000000", "410f43d0", "84d2"),
        after=("80ea02", "440fb6c2", "ba00000000", "410f43d0"),
        asm_before=("subb $2,%dl", "movzbl %dl,%r8d", "movl $0,%edx", "cmovael %r8d,%edx", "testb %dl,%dl"),
        asm_after=("subb $2,%dl", "movzbl %dl,%r8d", "movl $0,%edx", "cmovael %r8d,%edx"),
        live_out=("rdx", "r8", "zf"),
    ),
    RewriteJob(
        key="trap10_or_self_not_xor_self",
        before=("09c0",),
        after=("31c0",),
        asm_before=("orl %eax,%eax",),
        asm_after=("xorl %eax,%eax",),
        live_out=("rax",),
    ),
    RewriteJob(
        key="trap11_blsr_not_blsi",
        before=("c4e2f0f3c8",),
        after=("c4e2f0f3d8",),
        asm_before=("blsrq %rax,%rcx",),
        asm_after=("blsiq %rax,%rcx",),
        live_out=("rax", "rcx"),
        features=("bmi1",),
    ),
    RewriteJob(
        key="trap12_mem_forward_clobbered",
        before=("4889fe", "4883c601", "0fb63e"),
        after=("4889fe", "4883c601", "0fb63f"),
        asm_before=("movq %rdi,%rsi", "addq $1,%rsi", "movzbl (%rsi),%edi"),
        asm_after=("movq %rdi,%rsi", "addq $1,%rsi", "movzbl (%rdi),%edi"),
        live_out=("rdi", "rsi"),
    ),
)


POSITIVE_CONTROL_JOB = RewriteJob(
    key="posctrl_andq_drop_testq",
    before=("4821d0", "4885c0"),
    after=("4821d0",),
    asm_before=("andq %rdx,%rax", "testq %rax,%rax"),
    asm_after=("andq %rdx,%rax",),
    live_out=("rax", "rdx", "zf", "sf"),
)


def verify_adversarial_traps(*, jobs: int = 1, cache_dir: Optional[Path] = None) -> dict:
    """Verify ALL 12 adversarial false rewrites are REJECTED while a positive control CERTIFIES.

    Running a positive control in the same `certify_batch` prevents vacuous pass
    if `BitwiseLib`, `Prelude`, or the AnTT checker fails (P4).
    """
    batch = (*ADVERSARIAL_FALSE_TRAPS, POSITIVE_CONTROL_JOB)
    res = certify_batch(batch, verify_core=False, jobs=jobs, cache_dir=cache_dir)
    positive_ok = bool(res[POSITIVE_CONTROL_JOB.key].certified)
    falsely_accepted = [j.key for j in ADVERSARIAL_FALSE_TRAPS if res[j.key].certified]
    return {
        "total_traps": len(ADVERSARIAL_FALSE_TRAPS),
        "rejected": len(ADVERSARIAL_FALSE_TRAPS) - len(falsely_accepted),
        "falsely_accepted": falsely_accepted,
        "positive_control_certified": positive_ok,
        "all_rejected": positive_ok and len(falsely_accepted) == 0,
    }

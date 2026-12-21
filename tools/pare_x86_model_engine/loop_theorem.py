"""Arbitrary-length (`∀ n : Nat`) theorems for carry-chain loops as machine code (`axioms: none`).

For a loop body given as bytes, this module generates and checks an AnTT proof over Anthropic's
`x86-model` (`decodeBytes` and `Instr.dispatch`) in three layers:

  1. `dec_XX` / `at_XX`: every instruction of the body decodes to the expected `Instr`.
  2. `step_iter`: one round, from the top of the body to the `jne`, for either branch.
  3. `loop_correct_all_n`: any number of rounds, zero included.

The proof itself is in `antt/LoopPrelude.antt`, `antt/CodeRun.antt` and `antt/CarryLoop.antt`; what is
generated is the byte list and the two instances. The theorems hold for every load address, for every
answer to the choices and undefined values that the manuals leave open, and for equal operands or an
overlap with `dst` below `src`.

The theorem about the whole 250-byte function, of which the two loops are a part, is in
`full_theorem.py`.

Mutated bodies (`dec r9` made `sub r9, 1`, which clobbers CF; a pointer stride of 16) must fail.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Dict, Optional, Tuple

from .antt_runner import AnTTCheckResult, run_antt_project
from .code_layout import antt_source, carry_loop_terms, generate_code_module, place

PACKAGE = "PareLoopEngine"
SCHEMA = "pare-loop-theorem-v2"

SYSV_CALLEE_SAVED = ("rbx", "rbp", "r12", "r13", "r14", "r15", "rsp")

# The registers that `CarryLoop.antt` is about, and its name for each loop counter.
_DST, _SRC, _TMP = "rdi", "rsi", "r8"
_COUNTERS = {"rdx": "Counter.blocks", "r9": "Counter.limbs"}

LOOP_PRELUDE_SRC = antt_source("LoopPrelude")
_LOOP_MODULES = ("LoopPrelude", "CodeRun", "CarryLoop")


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


def loop_rows(spec: LoopCertSpec) -> Tuple[Tuple[str, str, str], ...]:
    """The body as `(hex, asm, Instr)` rows, with the instructions that a carry-chain loop must have."""
    if (spec.dst_reg, spec.src_reg, spec.tmp_reg) != (_DST, _SRC, _TMP) or spec.cnt_reg not in _COUNTERS:
        raise ValueError(
            f"{spec.name}: CarryLoop.antt is about dst={_DST}, src={_SRC}, tmp={_TMP} and a counter in "
            f"{sorted(_COUNTERS)}"
        )
    if spec.callee_saved != SYSV_CALLEE_SAVED:
        raise ValueError(f"{spec.name}: the callee-saved set is fixed to {SYSV_CALLEE_SAVED}")
    body_len = sum(len(h) // 2 for h in spec.body_hex)
    if spec.exit_rip - spec.loop_rip != body_len:
        raise ValueError(f"{spec.name}: exit_rip - loop_rip is not the {body_len} bytes of the body")
    terms = carry_loop_terms(spec.stride, spec.cnt_reg, body_len)
    if not len(spec.body_hex) == len(spec.body_asm) == len(terms):
        raise ValueError(f"{spec.name}: expected {len(terms)} instructions, got {len(spec.body_hex)}")
    return tuple(zip(spec.body_hex, spec.body_asm, terms))


_LOOP_THEOREM = """-- Generated by `loop_theorem.py`: the loop `{name}`, wherever it is loaded (`axioms: none`).
use PareLoopEngine.CarryLoop
use PareLoopEngine.CarryLoop.{{
  Body, Counter, Kept, NoClobber, Operands, Tail, chain, decInstr, lane_code, loop_all, operand_lane,
  round_code, tail_code,
}}
use PareLoopEngine.CodeRun.{{Reach, reach_trans}}
use PareLoopEngine.LoopPrelude.{{Flat64, FlatOutcome, World, boolToNat, limbsVal}}
use PareLoopEngine.{name}Code as Code
use PareLoopEngine.{name}Code.{{dialect, kernelCode}}
use X86.Base.Address.{{Contents, PAddr}}
use X86.Base.Bits.{{Bits}}
use X86.Base.Table
use X86.Config.Config.{{CpuModel}}
use X86.Decode.Encodable.{{decodeBytes}}
use X86.Init.{{
  Nat, [], addBits, addNat, eqNat, mulNat, refl, some, suc, if◌then◌else◌, ◌#◌, ◌*◌, ◌+◌, ◌==◌, ◌^◌, ◌∷◌, ◌≡◌, ◌⊎◌,
}}
use X86.State.Regs.{{Regs}}
use X86.State.Regs.Gpr.{{r9, rdi, rdx, rsi}}
use X86.Std.BitVec
from Prim.Native.Nat use ◌<◌, ◌≤◌

pub match_dec_cnt : decodeBytes dialect [ {dec_bytes} ] ≡ some (decInstr {cnt})
match_dec_cnt = Code.dec_{dec:02x}

pub loop_body : (base : Bits 64) (w : World) (c : CpuModel) → Body (kernelCode base) w c base 0 {tail} {stride}
unfolding chain
loop_body base w c r x0 p t d s hflat hd hs hops =
{lanes}
pub loop_tail : (base : Bits 64) (w : World) (c : CpuModel) → BitVec.toNat base + {size} < 140737488355328
    → Tail (kernelCode base) w c base 0 {tail} {size} {stride} {counter}
unfolding CarryLoop.counterReg
loop_tail base w c hbase r x cf mem t d s m =
    tail_code (kernelCode base) w c base {size} {tail} {n1} {n2} {n3} {n4} {step} {neg} 0 {counter} r x cf mem t d s m
      (Code.at_{t1:02x} base) (Code.at_{t2:02x} base) (Code.at_{t3:02x} base) (Code.at_{t4:02x} base) refl hbase omega

-- One round: `{stride}` limb(s), and back to the top unless the counter has reached zero.
pub step_iter : (base : Bits 64) (w : World) (c : CpuModel) (t : Nat) (mem : Contents) (r : Regs) (d s m : Nat)
    → BitVec.toNat base + {size} < 140737488355328
    → Flat64 r → r.rip ≡ base + 0 # 64
    → Table.get r.gpr rdi ≡ d # 64 → Table.get r.gpr rsi ≡ s # 64
    → Table.get r.gpr {cnt} ≡ suc m # 64 → suc m < 18446744073709551616
    → Operands w d s {stride}
    → let q = chain (mem, r.flags.cf) d s {stride} in
      (r' : Regs)
      × Reach (kernelCode base) w c (FlatOutcome.ok r mem t) (FlatOutcome.ok r' q.0 t)
      × (r'.rip ≡ (if m == 0 then base + {size} # 64 else base + 0 # 64))
      × (Table.get r'.gpr rdi ≡ (d + {step}) # 64)
      × (Table.get r'.gpr rsi ≡ (s + {step}) # 64)
      × (Table.get r'.gpr {cnt} ≡ m # 64)
      × (r'.flags.cf ≡ q.1)
      × Kept r' r
unfolding CarryLoop.counterReg
step_iter base w c t mem r d s m hbase =
    round_code (kernelCode base) w c base 0 {tail} {size} {stride} {counter} (loop_body base w c) (loop_tail base w c hbase) r mem t d s m

-- Every number of rounds.
pub loop_correct_all_n : (n : Nat) (base : Bits 64) (w : World) (c : CpuModel) (t : Nat) (mem0 : Contents) (r0 : Regs) (dst0 src0 : Nat)
    → BitVec.toNat base + {size} < 140737488355328
    → Flat64 r0 → r0.rip ≡ (if n == 0 then base + {size} # 64 else base + 0 # 64)
    → Table.get r0.gpr rdi ≡ dst0 # 64 → Table.get r0.gpr rsi ≡ src0 # 64
    → Table.get r0.gpr {cnt} ≡ n # 64 → n < 18446744073709551616
    → Operands w dst0 src0 ({stride} * n) → NoClobber dst0 src0 ({stride} * n)
    → (rf : Regs) × (memf : Contents)
      × Reach (kernelCode base) w c (FlatOutcome.ok r0 mem0 t) (FlatOutcome.ok rf memf t)
      × (rf.rip ≡ base + {size} # 64)
      × (limbsVal memf dst0 ({stride} * n) + boolToNat rf.flags.cf * (2 ^ (64 * ({stride} * n)))
          ≡ limbsVal mem0 dst0 ({stride} * n) + limbsVal mem0 src0 ({stride} * n) + boolToNat r0.flags.cf)
      × Kept rf r0
      × ((a : PAddr) → ((a < dst0) ⊎ (dst0 + 8 * ({stride} * n) ≤ a)) → Table.get memf a ≡ Table.get mem0 a)
unfolding CarryLoop.counterReg
loop_correct_all_n n base w c t mem0 r0 dst0 src0 hbase =
    loop_all (kernelCode base) w c base 0 {tail} {size} {stride} {counter} (loop_body base w c) (loop_tail base w c hbase) n r0 mem0 t dst0 src0
"""


def _generate_carry_loop_modules(spec: LoopCertSpec) -> Dict[str, str]:
    """The body's decode facts, then `step_iter` and `loop_correct_all_n` for it at any load address."""
    layout = place(loop_rows(spec))
    s = spec.stride
    lanes = []
    for j in range(s):
        ld, ad, st = layout[3 * j : 3 * j + 3]
        x_in = "x0" if j == 0 else f"x_{j - 1}"
        lanes += [
            f"    let (vd{j}, vs{j}, rs{j}, rd{j}, wd{j}) = operand_lane w d s {s} {j} omega hops in",
            f"    let (x_{j}, h{j}) = lane_code (kernelCode base) w c base {ld.offset} {ld.length} {ad.length} {st.length} {8 * j} r {x_in} (chain p d s {j}) t d s",
            f"      (Code.at_{ld.offset:02x} base) (Code.at_{ad.offset:02x} base) (Code.at_{st.offset:02x} base) hflat hd hs vd{j} vs{j} rs{j} rd{j} wd{j} in",
        ]
    run = f"h{s - 1}"
    for j in range(s - 2, -1, -1):
        run = f"(reach_trans (kernelCode base) w c _ _ _ h{j} {run})"
    lanes.append(f"    (x_{s - 1}, {run})\n")
    lea_s, lea_d, dec, jne = layout[3 * s :]
    size = jne.offset + jne.length
    theorem = _LOOP_THEOREM.format(
        name=spec.name,
        cnt=spec.cnt_reg,
        counter=_COUNTERS[spec.cnt_reg],
        dec=dec.offset,
        dec_bytes=", ".join(f"{b} # 8" for b in bytes.fromhex(dec.hex)),
        lanes="\n".join(lanes),
        n1=lea_s.length,
        n2=lea_d.length,
        n3=dec.length,
        n4=jne.length,
        neg=(1 << 64) - size,
        size=size,
        step=8 * s,
        stride=s,
        t1=lea_s.offset,
        t2=lea_d.offset,
        t3=dec.offset,
        t4=jne.offset,
        tail=lea_s.offset,
    )
    return {
        f"{spec.name}Code": generate_code_module(layout, spec.name, spec.features),
        spec.name: theorem,
    }


def _loop_modules() -> Dict[str, str]:
    return {m: antt_source(m) for m in _LOOP_MODULES}


def verify_loop_prelude(*, jobs: int = 1, cache_dir: Optional[Path] = None) -> AnTTCheckResult:
    """Check the shared proof modules with `antt check` and `antt-core --hashes`."""
    show_syms = [
        "LoopPrelude.runFlat_bind",
        "LoopPrelude.write64_outside",
        "LoopPrelude.read64_write64_same",
        "LoopPrelude.adcx64_carry_spec",
        "LoopPrelude.runFlat_locate64",
        "LoopPrelude.runFlat_load64",
        "LoopPrelude.runFlat_store64",
        "LoopPrelude.stepFlat_mov_load64",
        "LoopPrelude.stepFlat_adcx_mem64",
        "LoopPrelude.stepFlat_mov_store64",
        "LoopPrelude.stepFlat_lea64",
        "LoopPrelude.stepFlat_dec64",
        "LoopPrelude.stepFlat_jcc64",
        "CodeRun.loadedAt_offset",
        "CarryLoop.chain_value",
        "CarryLoop.loop_all",
    ]
    return run_antt_project(
        PACKAGE, _loop_modules(), show_symbols=show_syms, verify_core=True, jobs=jobs, cache_dir=cache_dir
    )


def verify_specs_match_loopsynth() -> dict:
    """Assert that the proofs are about the live bytes of `synth_adx_add_carry(unroll=8)`: all 250."""
    from pare_x86_loopsynth.synth import synth_adx_add_carry

    from .full_theorem import verify_layout_matches_loopsynth

    code = bytes(synth_adx_add_carry(unroll=8).code_bytes)
    slices = {}
    for key, spec in (("tail", adx_add_carry_tail_spec()), ("loop8", adx_add_carry_loop8_spec())):
        ours = b"".join(bytes.fromhex(h) for h in spec.body_hex)
        live = code[spec.loop_rip : spec.exit_rip]
        if ours != live:
            raise ValueError(
                f"{spec.name} bytes mismatch synth_adx_add_carry()[0x{spec.loop_rip:x}:0x{spec.exit_rip:x}]: "
                f"spec={ours.hex()} actual={live.hex()}"
            )
        slices[f"{key}_slice"] = [spec.loop_rip, spec.exit_rip]
        slices[f"{key}_len"] = len(live)
    full = verify_layout_matches_loopsynth()
    return {
        "code_sha256": full["code_sha256"],
        **slices,
        "full_len": full["bytes"],
        "instructions": full["instructions"],
        "matched": True,
    }


def certify_inductive_loop(
    spec: LoopCertSpec,
    *,
    verify_core: bool = True,
    jobs: int = 1,
    cache_dir: Optional[Path] = None,
) -> LoopCertResult:
    """Generate and check the arbitrary-length theorem for one loop body.

    The theorem quantifies over the load address, so `loop_rip` and `exit_rip` only give the length and
    say where the body stands in its kernel. For the two shipped families the bytes are first compared
    with the live ones; a difference raises `ValueError`.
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
    mods = {**_loop_modules(), **_generate_carry_loop_modules(spec)}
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
        error="" if ok else ("; ".join(f"{m}: {e}" for m, e in res.errors.items()) or res.antt_output[:600]),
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

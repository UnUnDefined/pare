"""Microarchitectural cost estimation via uiCA (Raptor Lake / Ice Lake / Skylake).

Provides:
1. Fast uiCA-calibrated per-instruction cost model (uops, latency, bytes) for
   egglog e-graph extraction.
2. Exact real uiCA subprocess evaluation (`estimate_uica`) on assembled x86-64
   machine-code sequences (with LRU caching and clean fallback if uiCA cannot
   simulate an instruction).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import iced_x86 as iced


UICA_SCRIPT = Path("/home/micah/work/pare-ood/ext_tools/uiCA/uiCA.py")
DEFAULT_ARCH = "RKL"


@dataclass(frozen=True)
class UiCAResult:
    arch: str
    cycles: float
    insn_count: int
    byte_count: int
    available: bool = True
    error: str = ""


# Raptor Lake (RKL) uiCA-calibrated cost table: (latency_x10, rtp_x100, uops)
# Lower is better. Cost in egglog combines critical-path latency + uop pressure.
RKL_OP_COSTS: dict[str, tuple[int, int, int]] = {
    "mov": (0, 25, 0),       # mov-elimination on RKL (still costs front-end slot)
    "mov_imm": (10, 25, 1),
    "movzx": (10, 25, 1),
    "movsx": (10, 25, 1),
    "add": (10, 25, 1),
    "sub": (10, 25, 1),
    "inc": (10, 25, 1),
    "dec": (10, 25, 1),
    "neg": (10, 25, 1),
    "not": (10, 25, 1),
    "and": (10, 25, 1),
    "or": (10, 25, 1),
    "xor": (10, 25, 1),
    "xor_zero": (0, 25, 0),
    "test": (10, 25, 1),
    "cmp": (10, 25, 1),
    "adc": (10, 50, 1),
    "sbb": (10, 50, 1),
    "shl_imm": (10, 50, 1),
    "shr_imm": (10, 50, 1),
    "sar_imm": (10, 50, 1),
    "ror_imm": (10, 50, 1),
    "rol_imm": (10, 50, 1),
    # Variable shifts by CL are 3 uops on Intel (flag preservation on CL==0)!
    "shl_cl": (15, 100, 3),
    "shr_cl": (15, 100, 3),
    "sar_cl": (15, 100, 3),
    "ror_cl": (15, 100, 3),
    "rol_cl": (15, 100, 3),
    # BMI1 / BMI2 single-uop instructions (no CL bottleneck, no flag bottleneck)
    "shlx": (10, 50, 1),
    "shrx": (10, 50, 1),
    "sarx": (10, 50, 1),
    "rorx": (10, 50, 1),
    "andn": (10, 50, 1),
    "blsi": (10, 50, 1),
    "blsr": (10, 50, 1),
    "blsmsk": (10, 50, 1),
    "bzhi": (10, 50, 1),
    "bextr": (20, 50, 2),
    "tzcnt": (30, 100, 1),
    "lzcnt": (30, 100, 1),
    "popcnt": (30, 100, 1),
    # LEA: 2-component (base+index or base+disp) = 1 cyc / 1 uop; 3-component = 3 cyc / 1 uop
    "lea_fast": (10, 50, 1),
    "lea_slow": (30, 100, 1),
    "imul": (30, 100, 1),
    "cmov": (10, 50, 1),
    "setcc": (10, 50, 1),
    "bswap": (20, 50, 2),
}


def static_cost_score(code: bytes) -> float:
    """Fast static uiCA-calibrated heuristic score (uop + front-end weighted)."""
    insns = list(iced.Decoder(64, code))
    total = 0.0
    for insn in insns:
        mn = insn.mnemonic
        if mn in (iced.Mnemonic.SHL, iced.Mnemonic.SHR, iced.Mnemonic.SAR, iced.Mnemonic.ROL, iced.Mnemonic.ROR):
            if insn.op1_kind == iced.OpKind.REGISTER and insn.op1_register == iced.Register.CL:
                total += 3.0
            else:
                total += 1.0
        elif mn in (iced.Mnemonic.SHLX, iced.Mnemonic.SHRX, iced.Mnemonic.SARX, iced.Mnemonic.RORX,
                    iced.Mnemonic.ANDN, iced.Mnemonic.BLSI, iced.Mnemonic.BLSR, iced.Mnemonic.BLSMSK,
                    iced.Mnemonic.BZHI):
            total += 0.9
        elif mn == iced.Mnemonic.BEXTR:
            total += 1.5
        elif mn == iced.Mnemonic.LEA:
            has_base = insn.memory_base != iced.Register.NONE
            has_idx = insn.memory_index != iced.Register.NONE
            has_disp = insn.memory_displacement != 0
            scale = insn.memory_index_scale
            if (has_base and has_idx and has_disp) or (has_base and has_idx and scale > 1):
                total += 1.4
            else:
                total += 0.85
        elif mn == iced.Mnemonic.IMUL:
            total += 2.5
        elif mn == iced.Mnemonic.MOV:
            if insn.op0_kind == iced.OpKind.REGISTER and insn.op1_kind == iced.OpKind.REGISTER:
                total += 0.6
            else:
                total += 1.0
        else:
            total += 1.0
    return total


@lru_cache(maxsize=512)
def estimate_uica(code: bytes, arch: str = DEFAULT_ARCH, uica_path: str = str(UICA_SCRIPT)) -> UiCAResult:
    """Measure throughput cycles/iteration on real uiCA for raw x86-64 bytes."""
    insns = list(iced.Decoder(64, code))
    if not code or any(i.is_invalid for i in insns):
        return UiCAResult(arch, float("inf"), len(insns), len(code), available=False, error="invalid_x86")
    script = Path(uica_path)
    if not script.exists():
        return UiCAResult(arch, static_cost_score(code), len(insns), len(code), available=False, error="uica_missing")
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "seq.bin"
        raw.write_bytes(code)
        try:
            out = subprocess.check_output(
                [
                    sys.executable,
                    str(script),
                    str(raw),
                    "-raw",
                    "-arch",
                    arch,
                    "-TPonly",
                    "-minIterations",
                    "10",
                    "-minCycles",
                    "250",
                ],
                stderr=subprocess.PIPE,
                text=True,
                timeout=15,
            ).strip()
            val = float(out.splitlines()[-1].strip())
            if not math.isfinite(val) or val <= 0:
                return UiCAResult(arch, static_cost_score(code), len(insns), len(code), available=False, error="bad_tp")
            return UiCAResult(arch, val, len(insns), len(code), available=True)
        except Exception as exc:
            return UiCAResult(arch, static_cost_score(code), len(insns), len(code), available=False, error=str(exc))


def compare_uica(orig: bytes, opt: bytes, arch: str = DEFAULT_ARCH) -> dict:
    """Compare original vs optimized sequences on uiCA (cycles, insns, bytes)."""
    r_orig = estimate_uica(orig, arch=arch)
    r_opt = estimate_uica(opt, arch=arch)
    # Require non-regression on uiCA cycles (with strict win on cycles OR equal cycles + fewer insns/bytes)
    cycle_delta = r_orig.cycles - r_opt.cycles
    improved = (
        (r_opt.cycles < r_orig.cycles - 1e-6)
        or (
            abs(r_opt.cycles - r_orig.cycles) <= 1e-6
            and (r_opt.insn_count < r_orig.insn_count or (r_opt.insn_count == r_orig.insn_count and r_opt.byte_count < r_orig.byte_count))
        )
    )
    return {
        "arch": arch,
        "orig_cycles": r_orig.cycles,
        "opt_cycles": r_opt.cycles,
        "cycle_delta": round(cycle_delta, 4),
        "speedup": round(r_orig.cycles / r_opt.cycles, 4) if r_opt.cycles > 0 and math.isfinite(r_orig.cycles) else 1.0,
        "orig_insns": r_orig.insn_count,
        "opt_insns": r_opt.insn_count,
        "orig_bytes": r_orig.byte_count,
        "opt_bytes": r_opt.byte_count,
        "uica_available": r_orig.available and r_opt.available,
        "improved": improved,
    }

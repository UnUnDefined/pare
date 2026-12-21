"""Microarchitectural uiCA cycle/throughput oracle for CEGIS candidate ranking."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Optional

UICA_PY = Path(os.getenv("PARE_UICA", "/home/micah/work/pare-ood/ext_tools/uiCA/uiCA.py"))


@dataclass(frozen=True)
class UiCAResult:
    arch: str
    elements_per_iter: int
    cycles_per_iter: float
    cycles_per_element: float
    bottleneck: str
    raw_output: str


def uica_available(uica_py: Path = UICA_PY) -> bool:
    return uica_py.is_file()


@lru_cache(maxsize=2048)
def _eval_uica_cached(asm_body: str, elements_per_iter: int, arch: str, uica_path_str: str) -> UiCAResult:
    with tempfile.TemporaryDirectory() as td:
        s_path = os.path.join(td, "loop.s")
        o_path = os.path.join(td, "loop.o")
        src = (
            ".intel_syntax noprefix\n"
            ".text\n"
            ".globl pare_cegis_uica_loop\n"
            "pare_cegis_uica_loop:\n"
            + asm_body
            + "\n"
        )
        with open(s_path, "w") as f:
            f.write(src)
        subprocess.check_call(["as", "--64", s_path, "-o", o_path])
        out = subprocess.check_output(
            ["python3", uica_path_str, o_path, "-arch", arch],
            text=True,
        )
    m_tp = re.search(r"Throughput \(in cycles per iteration\):\s*([0-9.]+)", out)
    if not m_tp:
        raise RuntimeError(f"failed to parse uiCA throughput:\n{out}")
    cpi = float(m_tp.group(1))
    m_bn = re.search(r"Bottleneck:\s*(.+)", out)
    bottleneck = m_bn.group(1).strip() if m_bn else "unknown"
    return UiCAResult(
        arch=arch,
        elements_per_iter=elements_per_iter,
        cycles_per_iter=cpi,
        cycles_per_element=cpi / elements_per_iter,
        bottleneck=bottleneck,
        raw_output=out,
    )


def evaluate_loop_uica(
    asm_body: str,
    *,
    elements_per_iter: int = 32,
    arch: str = "RKL",
    uica_py: Path = UICA_PY,
) -> UiCAResult:
    """Assemble an isolated hot loop and measure steady-state uiCA throughput."""
    if elements_per_iter <= 0:
        raise ValueError("elements_per_iter must be positive")
    return _eval_uica_cached(asm_body, elements_per_iter, arch, str(uica_py))


def compare_uica(
    baseline_asm: str,
    baseline_elems_per_iter: int,
    synth_asm: str,
    synth_elems_per_iter: int = 32,
    *,
    arch: str = "RKL",
) -> dict:
    base = evaluate_loop_uica(baseline_asm, elements_per_iter=baseline_elems_per_iter, arch=arch)
    opt = evaluate_loop_uica(synth_asm, elements_per_iter=synth_elems_per_iter, arch=arch)
    speedup = base.cycles_per_element / opt.cycles_per_element
    return {
        "arch": arch,
        "baseline_cpi": round(base.cycles_per_iter, 4),
        "baseline_elems_per_iter": base.elements_per_iter,
        "baseline_cycles_per_byte": round(base.cycles_per_element, 5),
        "synth_cpi": round(opt.cycles_per_iter, 4),
        "synth_elems_per_iter": opt.elements_per_iter,
        "synth_cycles_per_byte": round(opt.cycles_per_element, 5),
        "speedup_x": round(speedup, 3),
        "bottleneck": opt.bottleneck,
        "accepted": speedup > 1.05,
    }

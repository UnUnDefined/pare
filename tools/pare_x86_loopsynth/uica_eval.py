"""Microarchitectural uiCA cycle/throughput evaluation for x86-64 loops."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Optional

UICA_PY = Path("/home/micah/work/pare-ood/ext_tools/uiCA/uiCA.py")


@dataclass(frozen=True)
class UiCAResult:
    arch: str
    elements_per_iter: int
    cycles_per_iter: float
    cycles_per_element: float
    bottleneck: str
    raw_output: str


def evaluate_loop_uica(
    asm_body: str,
    *,
    elements_per_iter: int = 1,
    arch: str = "RKL",
    uica_py: Path = UICA_PY,
) -> UiCAResult:
    """Assemble an isolated hot inner loop and run uiCA throughput analysis."""
    if elements_per_iter <= 0:
        raise ValueError("elements_per_iter must be positive")
    with tempfile.TemporaryDirectory() as td:
        s_path = os.path.join(td, "loop.s")
        o_path = os.path.join(td, "loop.o")
        src = (
            ".intel_syntax noprefix\n"
            ".text\n"
            ".globl pare_uica_loop\n"
            "pare_uica_loop:\n"
            + asm_body
            + "\n"
        )
        with open(s_path, "w") as f:
            f.write(src)
        subprocess.check_call(["as", "--64", s_path, "-o", o_path])
        out = subprocess.check_output(
            ["python3", str(uica_py), o_path, "-arch", arch],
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


def compare_baseline_vs_synth_uica(
    baseline_asm: str,
    baseline_elems_per_iter: int,
    synth_asm: str,
    synth_elems_per_iter: int,
    *,
    arch: str = "RKL",
) -> dict:
    """Compare LLVM-23 baseline loop vs synthesized loop in uiCA."""
    base = evaluate_loop_uica(
        baseline_asm, elements_per_iter=baseline_elems_per_iter, arch=arch
    )
    opt = evaluate_loop_uica(
        synth_asm, elements_per_iter=synth_elems_per_iter, arch=arch
    )
    speedup = base.cycles_per_element / opt.cycles_per_element
    return {
        "arch": arch,
        "baseline_cpi": base.cycles_per_iter,
        "baseline_elems_per_iter": base.elements_per_iter,
        "baseline_cycles_per_elem": round(base.cycles_per_element, 4),
        "synth_cpi": opt.cycles_per_iter,
        "synth_elems_per_iter": opt.elements_per_iter,
        "synth_cycles_per_elem": round(opt.cycles_per_element, 4),
        "speedup_x": round(speedup, 3),
        "accepted": speedup > 1.05,
    }

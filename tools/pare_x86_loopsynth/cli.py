#!/usr/bin/env python3
"""CLI for Pare Formal x86-64 Loop Superoptimizer & SIMD/ADX Synthesizer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pare_x86_loopsynth.antt_cert import certify_all_families
from pare_x86_loopsynth.bench import run_full_benchmark_suite
from pare_x86_loopsynth.detector import (
    AsciiPredicate,
    detect_loops_from_rlib,
)
from pare_x86_loopsynth.smt_verify import (
    verify_adx_add_carry,
    verify_adx_mul_acc,
    verify_ascii_nibble_lut_universal,
    verify_avx2_ascii_mask,
    verify_no_carry_overflow_lemma,
)
from pare_x86_loopsynth.synth import (
    synth_adx_add_carry,
    synth_adx_mul_acc,
    synth_avx2_ascii_mask,
)
from pare_x86_loopsynth.uica_eval import compare_baseline_vs_synth_uica

LLVM_BASELINES = {
    "adx_mul_acc": (
        """
.Lloop:
    mov rax, r14
    add r9, [r10 + r14*8 - 0x18]
    adc r12, 0
    mulx rbp, r14, [r8 + r14*8]
    add r14, r9
    adc rbp, r12
    mov [r10 + rax*8 - 0x18], r14
    xor r9d, r9d
    add rbp, [r10 + rax*8 - 0x10]
    setb r9b
    mulx r12, r14, [r8 + rax*8 + 0x8]
    add r14, rbp
    adc r12, r9
    mov [r10 + rax*8 - 0x10], r14
    xor r9d, r9d
    add r12, [r10 + rax*8 - 0x8]
    setb r9b
    mulx rbp, r14, [r8 + rax*8 + 0x10]
    add r14, r12
    adc rbp, r9
    mov [r10 + rax*8 - 0x8], r14
    xor r12d, r12d
    add rbp, [r10 + rax*8]
    setb r12b
    mulx r9, r14, [r8 + rax*8 + 0x18]
    add r14, rbp
    mov [r10 + rax*8], r14
    lea r14, [rax + 4]
    adc r9, r12
    mov r12d, 0
    cmp [rsp + 0x38], r14
    jne .Lloop
""",
        4,
    ),
    "adx_add_carry": (
        """
.Lloop:
    mov r15, [rax + rcx*8]
    add dil, 0xff
    adc [rsi + rcx*8 - 0x38], r15
    mov rdi, [rax + rcx*8 + 0x8]
    adc [rsi + rcx*8 - 0x30], rdi
    mov rdi, [rax + rcx*8 + 0x10]
    adc [rsi + rcx*8 - 0x28], rdi
    mov rdi, [rax + rcx*8 + 0x18]
    adc [rsi + rcx*8 - 0x20], rdi
    mov rdi, [rax + rcx*8 + 0x20]
    adc [rsi + rcx*8 - 0x18], rdi
    mov rdi, [rax + rcx*8 + 0x28]
    adc [rsi + rcx*8 - 0x10], rdi
    mov rdi, [rax + rcx*8 + 0x30]
    adc [rsi + rcx*8 - 0x8], rdi
    mov rdi, [rax + rcx*8 + 0x38]
    adc [rsi + rcx*8], rdi
    lea rcx, [rcx + 8]
    setb dil
    cmp rbp, rcx
    jne .Lloop
""",
        8,
    ),
    "avx2_ascii_mask": (
        """
.Lloop:
    movzx edx, byte ptr [r10 + r11]
    cmp dl, 0x21
    setae sil
    shrx r9, r8, rdx
    or r9b, sil
    test dl, dl
    setns dl
    and cl, dl
    and cl, r9b
    inc r11
    cmp rax, r11
    jne .Lloop
""",
        1,
    ),
}


def cmd_scan(paths: list[str]) -> dict:
    summary = {}
    for p in paths:
        loops = detect_loops_from_rlib(p)
        counts: dict[str, int] = {}
        for lp in loops:
            counts[lp.family] = counts.get(lp.family, 0) + 1
        summary[str(p)] = {
            "total_detected": len(loops),
            "by_family": counts,
            "samples": [
                {
                    "family": lp.family,
                    "location": lp.location,
                    "insn_count": lp.insn_count,
                    "unroll_detected": lp.unroll_detected,
                    "metadata": lp.metadata,
                }
                for lp in loops[:10]
            ],
        }
    return summary


def cmd_certify() -> dict:
    k_mac8 = synth_adx_mul_acc(8)
    k_add8 = synth_adx_add_carry(8)
    xml_pred = AsciiPredicate.from_mask64_and_threshold(
        0x100002600, 0x21, ge_matches=True, ascii_only=True, mode="all_match"
    )
    ws_pred = AsciiPredicate.from_mask64_and_threshold(
        0x100002600, 0x21, ge_matches=False, ascii_only=True, mode="find_first_mismatch"
    )
    k_xml = synth_avx2_ascii_mask(xml_pred)
    k_ws = synth_avx2_ascii_mask(ws_pred)

    smt = {
        "no_carry_overflow_lemma": verify_no_carry_overflow_lemma().__dict__,
        "adx_mul_acc_disjoint": verify_adx_mul_acc(k_mac8, lengths=(0, 1, 2, 7, 8, 9, 16), aliasing="disjoint").__dict__,
        "adx_mul_acc_same_base": verify_adx_mul_acc(k_mac8, lengths=(0, 1, 7, 8, 9), aliasing="same_base").__dict__,
        "adx_add_carry_disjoint": verify_adx_add_carry(k_add8, lengths=(0, 1, 7, 8, 9, 16), aliasing="disjoint").__dict__,
        "avx2_xml_lut_universal": verify_ascii_nibble_lut_universal(xml_pred).__dict__,
        "avx2_xml_all_match": verify_avx2_ascii_mask(k_xml, xml_pred, lengths=(0, 1, 7, 31, 32, 33, 64, 65)).__dict__,
        "avx2_ws_find_first": verify_avx2_ascii_mask(k_ws, ws_pred, lengths=(0, 1, 7, 31, 32, 33, 64, 65)).__dict__,
    }

    certs = certify_all_families(k_mac8, k_add8, k_ws)
    antt = {k: v.__dict__ for k, v in certs.items()}

    uica = {
        "adx_mul_acc_u8": compare_baseline_vs_synth_uica(
            *LLVM_BASELINES["adx_mul_acc"], k_mac8.hot_loop_asm, 8, arch="RKL"
        ),
        "adx_add_carry_u8": compare_baseline_vs_synth_uica(
            *LLVM_BASELINES["adx_add_carry"], k_add8.hot_loop_asm, 8, arch="RKL"
        ),
        "avx2_ascii_mask": compare_baseline_vs_synth_uica(
            *LLVM_BASELINES["avx2_ascii_mask"], k_xml.hot_loop_asm, 32, arch="RKL"
        ),
    }

    return {"smt": smt, "antt": antt, "uica": uica}


def main() -> int:
    ap = argparse.ArgumentParser(description="Pare Formal x86-64 Loop Synthesizer")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_scan = sub.add_parser("scan", help="Scan ELF/rlib binaries for formal-ISA loop opportunities")
    p_scan.add_argument("binaries", nargs="+")
    sub.add_parser("certify", help="Run Bitwuzla+Z3, AnTT (axioms: none), and uiCA certification")
    p_bench = sub.add_parser("bench", help="Run native differential, guard-page, callgrind, and wallclock benchmarks")
    p_bench.add_argument("--no-wallclock", action="store_true")

    args = ap.parse_args()
    if args.cmd == "scan":
        out = cmd_scan(args.binaries)
    elif args.cmd == "certify":
        out = cmd_certify()
    elif args.cmd == "bench":
        out = run_full_benchmark_suite(run_wallclock=not args.no_wallclock)
    else:
        raise AssertionError(args.cmd)

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

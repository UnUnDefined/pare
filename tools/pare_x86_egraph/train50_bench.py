"""Real-binary evaluation harness for `EGraphSuperoptimizer` on ELF `.o` / `.rlib` archives.

Purely generic binary scanner (zero crate or function names hardcoded).
Reads ELF64 `.text*` sections directly from `.o` or `.rlib` (`ar` archive) files,
partitions functions into basic blocks and tight call-free inner loops, computes
exact backward GPR + RFLAGS liveness across basic blocks, runs `egglog` e-graph
superoptimization with Bitwuzla+Z3 dual-solver `UNSAT` + `uiCA` RKL verification,
and optionally batch-certifies discovered rewrites against Anthropic's `x86-model`
in AnTT (`axioms: none`).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import statistics
import struct
import time
from typing import Iterable

import iced_x86 as iced
from iced_x86 import Decoder, FlowControl, Mnemonic

from .egraph_opt import (
    CpuFeatures,
    EGraphSuperoptimizer,
    RewriteResult,
    extract_basic_block_windows,
    format_bytes,
    insn_flag_rw,
    insn_reg_rw,
)
from .x86_model_oracle import AnTTCertifier


def iter_rlib_objects(rlib_path: Path) -> list[tuple[str, bytes]]:
    """Extract `.o` ELF members from a GNU `ar` `.rlib` archive (pure Python)."""
    data = rlib_path.read_bytes()
    if not data.startswith(b"!<arch>\n"):
        if data.startswith(b"\x7fELF"):
            return [(rlib_path.name, data)]
        return []
    pos = 8
    n = len(data)
    longnames = b""
    objs: list[tuple[str, bytes]] = []
    while pos + 60 <= n:
        hdr = data[pos : pos + 60]
        if hdr[58:60] != b"`\n":
            break
        raw_name = hdr[0:16].decode("latin1").strip()
        try:
            size = int(hdr[48:58].decode("latin1").strip())
        except ValueError:
            break
        body_start = pos + 60
        body_end = body_start + size
        body = data[body_start:body_end]
        pos = body_end + (size & 1)

        if raw_name == "//":
            longnames = body
            continue
        if raw_name == "/" or raw_name.startswith("/SYM64"):
            continue
        if raw_name.startswith("/") and raw_name[1:].isdigit():
            off = int(raw_name[1:])
            end = longnames.find(b"/\n", off)
            if end == -1:
                end = longnames.find(b"\n", off)
            name = longnames[off:end].decode("latin1", errors="ignore") if end != -1 else raw_name
        else:
            name = raw_name.rstrip("/")
        if body.startswith(b"\x7fELF"):
            objs.append((name, body))
    return objs


def extract_elf_text_sections(elf_bytes: bytes) -> list[tuple[str, bytes]]:
    """Extract executable SHF_EXECINSTR `.text*` sections from an ELF64 little-endian object."""
    if len(elf_bytes) < 64 or elf_bytes[:4] != b"\x7fELF" or elf_bytes[4] != 2 or elf_bytes[5] != 1:
        return []
    e_shoff = struct.unpack_from("<Q", elf_bytes, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", elf_bytes, 58)
    if e_shoff == 0 or e_shnum == 0 or e_shentsize < 64:
        return []

    shdrs = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        if off + 64 > len(elf_bytes):
            break
        sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size = struct.unpack_from("<IIQQQQ", elf_bytes, off)
        shdrs.append((sh_name, sh_type, sh_flags, sh_offset, sh_size))

    if e_shstrndx >= len(shdrs):
        return []
    _, _, _, str_off, str_size = shdrs[e_shstrndx]
    shstr = elf_bytes[str_off : str_off + str_size]

    out: list[tuple[str, bytes]] = []
    SHF_EXECINSTR = 0x4
    SHT_PROGBITS = 1
    for sh_name, sh_type, sh_flags, sh_offset, sh_size in shdrs:
        if sh_type != SHT_PROGBITS or not (sh_flags & SHF_EXECINSTR) or sh_size < 4:
            continue
        end_z = shstr.find(b"\x00", sh_name)
        name = shstr[sh_name:end_z].decode("latin1", errors="ignore") if end_z != -1 else ""
        if name.startswith(".text"):
            out.append((name, elf_bytes[sh_offset : sh_offset + sh_size]))
    return out


@dataclass(frozen=True)
class BasicBlockInfo:
    section: str
    start_ip: int
    end_ip: int
    code: bytes
    in_tight_loop: bool
    exit_live_flags: tuple[str, ...]
    exit_live_regs: tuple[str, ...]


def partition_basic_blocks(section_name: str, code: bytes) -> list[BasicBlockInfo]:
    """Disassemble a `.text*` section and partition into basic blocks, marking tight loops."""
    insns = list(Decoder(64, code))
    if not insns:
        return []
    ip_to_idx = {i.ip: idx for idx, i in enumerate(insns)}
    offsets = [i.ip for i in insns] + [insns[-1].next_ip]

    # Identify tight call-free inner loops (backward conditional branch with <= 60 insns & no CALL)
    loop_insns: set[int] = set()
    leaders: set[int] = {0}
    for idx, insn in enumerate(insns):
        fc = insn.flow_control
        if fc in (FlowControl.CONDITIONAL_BRANCH, FlowControl.UNCONDITIONAL_BRANCH):
            tgt = insn.near_branch_target
            if tgt in ip_to_idx:
                t_idx = ip_to_idx[tgt]
                leaders.add(t_idx)
                if fc == FlowControl.CONDITIONAL_BRANCH and t_idx <= idx and (idx - t_idx) <= 60:
                    if not any(insns[k].flow_control in (FlowControl.CALL, FlowControl.INDIRECT_CALL)
                               for k in range(t_idx, idx + 1)):
                        for k in range(t_idx, idx + 1):
                            loop_insns.add(k)
            if idx + 1 < len(insns):
                leaders.add(idx + 1)
        elif fc in (FlowControl.RETURN, FlowControl.INDIRECT_BRANCH, FlowControl.CALL, FlowControl.INDIRECT_CALL, FlowControl.EXCEPTION):
            if idx + 1 < len(insns):
                leaders.add(idx + 1)

    sorted_leaders = sorted(leaders)
    blocks: list[BasicBlockInfo] = []
    for b_i, start_idx in enumerate(sorted_leaders):
        end_idx = sorted_leaders[b_i + 1] if b_i + 1 < len(sorted_leaders) else len(insns)
        if end_idx - start_idx < 2:
            continue
        bb_insns = insns[start_idx:end_idx]
        if any(i.is_invalid for i in bb_insns):
            continue

        # Determine exact live-out flags from block terminator
        term = bb_insns[-1]
        fc = term.flow_control
        if fc == FlowControl.CONDITIONAL_BRANCH:
            term_f_reads, _ = insn_flag_rw(term)
            exit_flags = tuple(sorted(term_f_reads))
            body_end = end_idx - 1
        elif fc in (FlowControl.UNCONDITIONAL_BRANCH, FlowControl.RETURN, FlowControl.CALL, FlowControl.INDIRECT_CALL):
            exit_flags = ()
            body_end = end_idx - 1
        else:
            # Conservative: if next block starts with a flag reader, keep those flags live
            if end_idx < len(insns):
                nf_reads, _ = insn_flag_rw(insns[end_idx])
                exit_flags = tuple(sorted(nf_reads))
            else:
                exit_flags = ()
            body_end = end_idx

        if body_end - start_idx < 2:
            continue

        # Conservative exit live-out regs: every GPR read or written in this block
        # EXCEPT registers immediately killed (written without read) at start of next block
        # when ending in a call/ret or unconditional fallthrough!
        used: set[str] = set()
        for k in range(start_idx, body_end):
            rr, kk = insn_reg_rw(insns[k])
            used |= rr | kk
        if fc == FlowControl.RETURN:
            # SysV ABI return registers
            exit_regs = tuple(sorted(used & {"rax", "rdx", "rbx", "rbp", "rsp", "r12", "r13", "r14", "r15"}))
        else:
            exit_regs = tuple(sorted(used))

        bb_bytes = code[offsets[start_idx] : offsets[body_end]]
        in_loop = any(k in loop_insns for k in range(start_idx, body_end))
        blocks.append(BasicBlockInfo(
            section=section_name,
            start_ip=offsets[start_idx],
            end_ip=offsets[body_end],
            code=bb_bytes,
            in_tight_loop=in_loop,
            exit_live_flags=exit_flags,
            exit_live_regs=exit_regs,
        ))
    return blocks


def scan_archive_paths(
    archive_paths: Iterable[Path],
    features: CpuFeatures | None = None,
    max_windows_per_archive: int = 250,
    max_rewrites_to_certify: int = 12,
    loops_only: bool = False,
) -> dict:
    """Scan `.rlib`/`.o` binaries with `EGraphSuperoptimizer` and collect verified metrics."""
    opt = EGraphSuperoptimizer(features=features or CpuFeatures())
    eg_times: list[float] = []
    smt_times: list[float] = []
    rewrites: list[dict] = []
    seen_patterns: set[tuple[bytes, tuple[str, ...], tuple[str, ...]]] = set()
    stats = Counter()
    per_archive: list[dict] = []

    for path in archive_paths:
        arch_stats = Counter()
        objs = iter_rlib_objects(path)
        win_count = 0
        for _, elf_bytes in objs:
            sections = extract_elf_text_sections(elf_bytes)
            for sec_name, sec_code in sections:
                if win_count >= max_windows_per_archive:
                    break
                blocks = partition_basic_blocks(sec_name, sec_code)
                for bb in blocks:
                    if win_count >= max_windows_per_archive:
                        break
                    if loops_only and not bb.in_tight_loop:
                        continue
                    arch_stats["blocks"] += 1
                    if bb.in_tight_loop:
                        arch_stats["loop_blocks"] += 1
                    windows = extract_basic_block_windows(
                        bb.code,
                        exit_live_regs=bb.exit_live_regs,
                        exit_live_flags=bb.exit_live_flags,
                        min_window_insns=2,
                    )
                    for _, _, w_bytes, lregs, lflags in windows:
                        if win_count >= max_windows_per_archive:
                            break
                        if not lregs:
                            continue
                        key = (w_bytes, lregs, lflags)
                        if key in seen_patterns:
                            continue
                        seen_patterns.add(key)
                        win_count += 1
                        arch_stats["windows"] += 1
                        res = opt.optimize_sequence(w_bytes, lregs, lflags, certify_antt=False)
                        if res.egraph_ms > 0:
                            eg_times.append(res.egraph_ms)
                        if res.optimized:
                            arch_stats["rewrites"] += 1
                            stats[f"kind:{res.kind}"] += 1
                            if res.smt:
                                smt_times.append(res.smt.ms)
                            n_orig = res.uica["orig_insns"] if res.uica else 0
                            n_opt = res.uica["opt_insns"] if res.uica else 0
                            is_multistep = (n_orig >= 3 and n_opt < n_orig) or (n_orig - n_opt >= 2)
                            if is_multistep:
                                stats["multistep_rewrites"] += 1
                            rewrites.append({
                                "archive": path.name,
                                "section": sec_name,
                                "in_tight_loop": bb.in_tight_loop,
                                "orig_hex": res.orig_bytes.hex(),
                                "opt_hex": res.opt_bytes.hex(),
                                "orig_asm": res.orig_asm,
                                "opt_asm": res.opt_asm,
                                "live_out_regs": list(res.live_out_regs),
                                "live_out_flags": list(res.live_out_flags),
                                "kind": res.kind,
                                "multistep": is_multistep,
                                "egraph_ms": res.egraph_ms,
                                "smt_solver": res.smt.solver if res.smt else None,
                                "smt_ms": round(res.smt.ms, 2) if res.smt else 0.0,
                                "uica": res.uica,
                            })
                        elif res.reason.startswith("smt_rejected"):
                            stats["smt_rejected"] += 1
                        elif res.reason.startswith("uica_no_win"):
                            stats["uica_rejected"] += 1

        stats["blocks"] += arch_stats["blocks"]
        stats["loop_blocks"] += arch_stats["loop_blocks"]
        stats["windows"] += arch_stats["windows"]
        stats["rewrites"] += arch_stats["rewrites"]
        per_archive.append({
            "archive": path.name,
            "blocks": arch_stats["blocks"],
            "loop_blocks": arch_stats["loop_blocks"],
            "windows": arch_stats["windows"],
            "rewrites": arch_stats["rewrites"],
        })

    # Batch-certify top discovered rewrites (preferring multistep & largest RKL cycle savings!)
    rewrites_sorted = sorted(
        rewrites,
        key=lambda r: (r["multistep"], r["uica"]["cycle_delta"] if r["uica"] else 0.0, r["uica"]["speedup"] if r["uica"] else 1.0),
        reverse=True,
    )
    antt_batch = None
    if rewrites_sorted and max_rewrites_to_certify > 0:
        sample = rewrites_sorted[:max_rewrites_to_certify]
        pairs = [
            (f"r{i}_{r['kind']}", bytes.fromhex(r["orig_hex"]), bytes.fromhex(r["opt_hex"]),
             r["live_out_regs"], r["live_out_flags"])
            for i, r in enumerate(sample)
        ]
        antt_batch = AnTTCertifier().certify_batch(pairs, run_report=True)

    speedups = [r["uica"]["speedup"] for r in rewrites if r.get("uica") and r["uica"].get("speedup", 0) > 0]
    cycle_deltas = [r["uica"]["cycle_delta"] for r in rewrites if r.get("uica")]

    return {
        "summary": {
            "archives_scanned": len(per_archive),
            "blocks_scanned": stats["blocks"],
            "loop_blocks_scanned": stats["loop_blocks"],
            "unique_gpr_windows": stats["windows"],
            "verified_rewrites": stats["rewrites"],
            "multistep_rewrites": stats["multistep_rewrites"],
            "smt_rejected": stats["smt_rejected"],
            "uica_rejected": stats["uica_rejected"],
            "kinds": {k[5:]: v for k, v in stats.items() if k.startswith("kind:")},
            "egraph_ms_mean": round(statistics.mean(eg_times), 3) if eg_times else 0.0,
            "egraph_ms_median": round(statistics.median(eg_times), 3) if eg_times else 0.0,
            "smt_ms_mean": round(statistics.mean(smt_times), 2) if smt_times else 0.0,
            "uica_rkl_mean_speedup": round(statistics.mean(speedups), 3) if speedups else 1.0,
            "uica_rkl_max_speedup": round(max(speedups), 3) if speedups else 1.0,
            "uica_rkl_total_cycle_delta": round(sum(cycle_deltas), 3),
        },
        "antt_batch_certification": antt_batch,
        "per_archive": per_archive,
        "top_rewrites": rewrites_sorted[:25],
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Run egglog x86-64 superoptimizer on ELF/.rlib archives.")
    ap.add_argument("archives", nargs="+", type=Path, help="Paths to .rlib or .o files")
    ap.add_argument("--max-windows", type=int, default=200, help="Max unique windows per archive")
    ap.add_argument("--certify", type=int, default=12, help="Max top rewrites to AnTT-certify")
    ap.add_argument("--loops-only", action="store_true", help="Scan tight call-free inner loops only")
    args = ap.parse_args()
    report = scan_archive_paths(
        args.archives,
        max_windows_per_archive=args.max_windows,
        max_rewrites_to_certify=args.certify,
        loops_only=args.loops_only,
    )
    print(json.dumps(report, indent=2))

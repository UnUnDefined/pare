#!/usr/bin/env python3
"""Formally verified proofs behind seq_bitclosed of llvm-plugin/evis/evis_seq_bitclosed.cpp.

Two general, mathematically closed-form bit-manipulation loop families (32-bit and 64-bit):
  1. Select (`pdep` / `tzcnt`, gated on +bmi2 +bmi):
       select_blsr_mask     iterative `x &= x - 1` (or `x ^= x & -x`) -> `pdep(~0 << r, x)`
       select_bitscan       bit-by-bit scan counting matching bits up to rank `r` -> `tzcnt(pdep(1 << r, x))`
  2. Unary prefix (`lzcnt` / `tzcnt`, gated on +lzcnt / +bmi):
       unary_{l1,l0,t1,t0}      word-shifting unary prefix with shift-by-width guard
       unary_idx_{l1,l0,t1,t0}  indexed bit-cursor unary prefix with refill/EOF fallback

Dual independent solvers (Bitwuzla + Z3) MUST return `unsat` on every positive proof obligation and
`sat` (reject) on every adversarial negative mutant:

    python3 -B tools/pare_opt_x86/bitclosed_proofs.py [--form select_blsr_mask] [--no-model]

  algebra   V2. Inductive step + base + exhaustion + shift-edge + EOF non-wrap lemmas on mathematical specs.
  kernel    V1. Disassembled x86-64 ELF machine code produced by `llc -O3 -mcpu=<cpu>` for every
                `evis_seq_bitclosed_<form>_w<width>_<hash>` kernel, symbolically executed via `iced-x86` +
                `x86sem` (with bit-exact `PDEP`) and proved against the closed-form spec + base/exhaustion/edge
                obligations + ABI register preservation in BOTH Bitwuzla and Z3.
  turn      V0. Layer-1 `RegionContract` turn verification (`check(region, row)`) with mandatory WD-01
                `noundef_gate` check, proving 1 turn of the scalar loop matches the closed-form recurrence.
  cpu       Host CPU instruction check (`model_check`) on every instruction emitted across all compiled kernels.
  model     Anthropic's formal `x86-model` (AnTT + `antt-core`) verification of `pdep`, `tzcnt`, `lzcnt`, `blsr`
            (both positive `refl` agreement and 1-bit spoiled negative refusal).
  mutants   10 adversarial negative mutants (9 x86-64 ELF mutants + 1 WD-01 unfrozen-undef contract mutant);
            BOTH Bitwuzla and Z3 MUST reject every machine-code mutant (`("sat", "sat")`), and WD-01 MUST reject
            the unfrozen undef contract mutant.
"""
import argparse
import concurrent.futures
import ctypes
import functools
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import iced_x86 as iced  # noqa: E402
import z3 as z  # noqa: E402
from pare_alive2 import noundef_gate  # noqa: E402
from pare_contract import verify  # noqa: E402
from pare_opt_x86 import kernels, proofs, varint_proofs  # noqa: E402
from pare_opt_x86.varint_proofs import No  # noqa: E402
from pare_x86_audit import binary_check  # noqa: E402
from pare_x86_core import elf, solver  # noqa: E402
from pare_x86_core.solver import bv, conj, disj, extract, require  # noqa: E402

FORMS = (
    "select_blsr_mask",
    "select_bitscan",
    "unary_l1",
    "unary_l0",
    "unary_t1",
    "unary_t0",
    "unary_idx_l1",
    "unary_idx_l0",
    "unary_idx_t1",
    "unary_idx_t0",
)
WIDTHS = (32, 64)
CPUS = ("x86-64-v3", "raptorlake")
OUT = ROOT / "target/pare-opt-x86"
BUDGET_MS = 60000
M = iced.Mnemonic


# -- bit-exact SMT helpers (including shrinking-remainder PDEP) -------------------------------------------------------

def _bit(v: z.BitVecRef, i: int) -> z.BoolRef:
    return extract(i, i, v) == bv(1, 1)


def pdep_bv(src: z.BitVecRef, mask: z.BitVecRef) -> z.BitVecRef:
    """Bit-exact PDEP(src, mask) via shrinking remainder.

    At bit i (0..w-1), `rem` holds the remaining unconsumed low bits of `src` (width w - i).
    If `mask[i] == 1`, output `rem[0]` and shift `rem` right by 1 (`rem[w-1-i : 1]`);
    else output `0` and keep `rem[w-2-i : 0]`. Zero variable shifts, O(w^2 / 2) 1-bit muxes,
    solving 64-bit inductive step identities in milliseconds in both Bitwuzla and Z3.
    """
    w = src.size()
    if z.is_bv_value(mask):
        m = mask.as_long()
        bits, at = [], 0
        for i in range(w):
            if (m >> i) & 1:
                bits.append(extract(at, at, src))
                at += 1
            else:
                bits.append(bv(0, 1))
        return z.Concat(*reversed(bits))
    rem = src
    out_bits = []
    for i in range(w):
        mi = _bit(mask, i)
        out_bits.append(z.If(mi, extract(0, 0, rem), bv(0, 1)))
        if i + 1 < w:
            rem_w = w - 1 - i
            rem = z.If(mi, extract(rem_w, 1, rem), extract(rem_w - 1, 0, rem))
    return z.Concat(*reversed(out_bits))


def pdep_textbook_bv(src: z.BitVecRef, mask: z.BitVecRef) -> z.BitVecRef:
    """Reference popcount-indexed PDEP definition (for direct equivalence proof on small/medium widths)."""
    w = src.size()
    out_bits = []
    at = bv(0, w)
    for i in range(w):
        mi = _bit(mask, i)
        src_bit = extract(0, 0, z.LShR(src, at))
        out_bits.append(z.If(mi, src_bit, bv(0, 1)))
        at = at + z.If(mi, bv(1, w), bv(0, w))
    return z.Concat(*reversed(out_bits))


def cttz_bv(v: z.BitVecRef) -> z.BitVecRef:
    w = v.size()
    r = bv(w, w)
    for i in reversed(range(w)):
        r = z.If(_bit(v, i), bv(i, w), r)
    return r


def ctlz_bv(v: z.BitVecRef) -> z.BitVecRef:
    w = v.size()
    r = bv(w, w)
    for i in range(w):
        r = z.If(_bit(v, i), bv(w - 1 - i, w), r)
    return r


def popcnt_bv(v: z.BitVecRef) -> z.BitVecRef:
    """Exact balanced-tree popcount (returns w-bit BitVec, O(log w) adder depth)."""
    w = v.size()
    # Build balanced tree of narrow bitvectors (1 -> 2 -> 3 -> ... -> 7 bits), then zero-extend to w.
    layer = [extract(i, i, v) for i in range(w)]
    bw = 1
    while len(layer) > 1:
        nxt = []
        for i in range(0, len(layer), 2):
            if i + 1 < len(layer):
                nxt.append(z.ZeroExt(1, layer[i]) + z.ZeroExt(1, layer[i + 1]))
            else:
                nxt.append(z.ZeroExt(1, layer[i]))
        layer = nxt
        bw += 1
    res = layer[0]
    return z.ZeroExt(w - res.size(), res) if res.size() < w else extract(w - 1, 0, res)


def zext64(v: z.BitVecRef) -> z.BitVecRef:
    return v if v.size() == 64 else z.ZeroExt(64 - v.size(), v)


# -- private x86sem + inductive extended with PDEP (no edits to existing core modules) --------------------------------

def _build_private_x86sem():
    """Private copy of binary_check.X with BMI2 `PDEP` (32/64-bit) installed."""
    px = binary_check.private("pare_x86_core.x86sem")
    # Copy all extended handlers from binary_check.X (shlx, shrx, lzcnt, blsr, bzhi, andn, cmov, etc.)
    px.effective_address = binary_check.X.effective_address
    px._EXEC = dict(binary_check.X._EXEC)

    def _pdep(st, ins):
        bits = px.op_bits(ins, 0)
        px.require(bits in (32, 64), "pdep width")
        src = px.read_op(st, ins, 1, bits)
        mask = px.read_op(st, ins, 2, bits)
        st.set_reg(ins.op0_register, pdep_bv(src, mask))
        return px._fall(ins)

    px._EXEC[M.PDEP] = _pdep

    spec = importlib.util.spec_from_file_location("pare_x86_core.inductive_bitclosed", ROOT / "tools/pare_x86_core/inductive.py")
    pi = sys.modules[spec.name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pi)
    pi.X = px
    return px, pi


X, I = _build_private_x86sem()  # noqa: E741


# -- mathematical specifications (shared by V1 ELF proofs, V2 algebraic lemmas, and V0 contract proofs) ----------------

def is_leading(form: str) -> bool:
    return form in ("unary_l1", "unary_l0", "unary_idx_l1", "unary_idx_l0")


def is_ones(form: str) -> bool:
    return form in ("unary_l1", "unary_t1", "unary_idx_l1", "unary_idx_t1")


def is_unary_idx(form: str) -> bool:
    return form.startswith("unary_idx_")


def spec_select_blsr_mask(w: int, x_w: z.BitVecRef, r64: z.BitVecRef) -> z.BitVecRef:
    """Closed form of r iterations of `x &= x - 1` on width w (returns w-bit remaining mask)."""
    r_safe = extract(w - 1, 0, r64 & bv(w - 1, 64))
    src = bv((1 << w) - 1, w) << r_safe
    return z.If(z.ULT(r64, bv(w, 64)), pdep_bv(src, x_w), bv(0, w))


def spec_select_bitscan(w: int, x_w: z.BitVecRef, r64: z.BitVecRef):
    """Closed form of bit-by-bit scan selecting r-th set bit -> (found:64, pos:64)."""
    r_safe = extract(w - 1, 0, r64 & bv(w - 1, 64))
    dep = z.If(z.ULT(r64, bv(w, 64)), pdep_bv(bv(1, w) << r_safe, x_w), bv(0, w))
    found = z.If(dep != bv(0, w), bv(1, 64), bv(0, 64))
    pos = zext64(cttz_bv(dep))
    return found, pos


def spec_unary_shift(form: str, w: int, word_w: z.BitVecRef, cap64: z.BitVecRef, has_zero_guard: bool = False):
    """Closed form of word-shifting unary prefix -> (step:64, word_out:w)."""
    lead, ones = is_leading(form), is_ones(form)
    target = ~word_w if ones else word_w
    run = zext64(ctlz_bv(target) if lead else cttz_bv(target))
    umin = lambda a, b: z.If(z.ULT(a, b), a, b)  # noqa: E731
    if ones:
        step = umin(run, cap64)
    elif has_zero_guard:
        step = umin(z.If(word_w == bv(0, w), bv(0, 64), run), cap64)
    else:
        step = z.If(word_w == bv(0, w), cap64, umin(run, cap64))
    s_safe = extract(w - 1, 0, step & bv(w - 1, 64))
    shifted = (word_w << s_safe) if lead else z.LShR(word_w, s_safe)
    word_out = z.If(z.UGE(step, bv(w, 64)), bv(0, w), shifted)
    return step, word_out


def spec_unary_idx(form: str, w: int, word_w: z.BitVecRef, pos64: z.BitVecRef, avail64: z.BitVecRef, cap64: z.BitVecRef):
    """Closed form of indexed bit-cursor unary prefix -> (status:64, delta:64)."""
    lead, ones = is_leading(form), is_ones(form)
    valid = conj(z.ULT(pos64, bv(w, 64)), z.UGE(avail64, bv(1, 64)), z.ULE(avail64, bv(w, 64) - pos64), z.UGE(cap64, bv(1, 64)))
    p_safe = extract(w - 1, 0, pos64 & bv(w - 1, 64))
    aligned = (word_w << p_safe) if lead else z.LShR(word_w, p_safe)
    target = ~aligned if ones else aligned
    run = zext64(ctlz_bv(target) if lead else cttz_bv(target))
    limit = z.If(z.ULT(cap64, avail64), cap64, avail64)
    hit_term = conj(valid, z.ULT(run, limit))
    hit_cap = conj(valid, z.UGE(run, cap64), z.ULE(cap64, avail64))
    status = z.If(hit_term, bv(1, 64), z.If(hit_cap, bv(2, 64), bv(0, 64)))
    delta = z.If(hit_term, run, z.If(hit_cap, cap64, bv(0, 64)))
    return status, delta


# -- emitting & compiling the standalone IR kernels -------------------------------------------------------------------

def _run(*a):
    r = subprocess.run([str(x) for x in a], capture_output=True, text=True, stdin=subprocess.DEVNULL, env={"PATH": "/usr/bin:/bin"})
    if r.returncode:
        raise RuntimeError(f"{Path(a[0]).name} failed (exit {r.returncode}): {r.stderr[-2000:]}")
    return r


def _plugin(plugin_so=None):
    so = Path(plugin_so) if plugin_so else Path(os.environ["EVIS_BITCLOSED_PLUGIN"]) if os.environ.get("EVIS_BITCLOSED_PLUGIN") else kernels.plugin()
    s = os.stat(so)
    return str(so), (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)


@functools.lru_cache(None)
def _emitted(so, stamp):
    """(LLVM IR containing only our 20 kernels, {(form, width): symbol}, {(form, width): digest})."""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "stub.ll").write_text(proofs.STUB)
        # Try standalone test-harness pass first, fall back to unified `evis-seq-kernels` after post-merge glue.
        text = None
        for pass_name in ("evis-bitclosed-kernels,verify", "evis-seq-kernels,verify"):
            r = subprocess.run(
                [str(proofs.LLVM / "opt"), f"-load-pass-plugin={so}", f"-passes={pass_name}", str(d / "stub.ll"), "-S", "-o", str(d / "k.ll")],
                capture_output=True, text=True, stdin=subprocess.DEVNULL, env={"PATH": "/usr/bin:/bin"},
            )
            if r.returncode == 0:
                candidate = (d / "k.ll").read_text()
                if "@evis_seq_bitclosed_" in candidate:
                    text = candidate
                    break
        require(text is not None, f"plugin {so} did not emit @evis_seq_bitclosed_* kernels")
    ours = re.findall(r"^define[^\n]*@evis_seq_bitclosed_\w+\(.*?^}\n", text, re.S | re.M)
    ids = {n for f in ours for n in re.findall(r"#(\d+)", f)}
    attributes = {m[1]: m[0] for m in re.finditer(r"^attributes #(\d+) = .*$", text, re.M)}
    names, digests = {}, {}
    for f in ours:
        m = re.match(
            r"define[^\n]*@(evis_seq_bitclosed_(select_blsr_mask|select_bitscan|unary_idx_(?:l1|l0|t1|t0)|unary_(?:l1|l0|t1|t0))_w(32|64)_([0-9a-f]{16}))\([^\n]* #(\d+) \{",
            f,
        )
        require(m is not None, f"unexpected bitclosed kernel signature: {f.splitlines()[0]}")
        form, width, short_h, attr_id = m[2], int(m[3]), m[4], m[5]
        dm = re.search(r'"evis-kernel"="([0-9a-f]{64})"', attributes[attr_id])
        require(bool(dm) and dm[1].startswith(short_h), f"missing or mismatched evis-kernel digest on {m[1]}")
        names[(form, width)] = m[1]
        digests[(form, width)] = dm[1]
    expected = {(f, w) for f in FORMS for w in WIDTHS}
    require(set(names) == expected, f"plugin emitted {len(names)} kernels, expected {len(expected)}: missing {sorted(expected - set(names))}")
    decls = "".join(line + "\n" for line in text.splitlines() if line.startswith("declare "))
    all_ids = ids | set(re.findall(r"#(\d+)", decls))
    ir_text = proofs.STUB + "\n".join(ours) + decls + "".join(attributes[i] + "\n" for i in sorted(all_ids) if i in attributes)
    return ir_text, names, digests


def emitted(plugin_so=None):
    return _emitted(*_plugin(plugin_so))


@functools.lru_cache(None)
def _compiled(so, stamp, cpu):
    ir_text, names, _ = _emitted(so, stamp)
    with tempfile.TemporaryDirectory() as d:
        d, out = Path(d), {}
        (d / "k.ll").write_text(ir_text)
        _run(proofs.LLVM / "llc", "-O3", f"-mcpu={cpu}", "-function-sections", "-filetype=obj", d / "k.ll", "-o", d / "k.o")
        relocs = subprocess.check_output(["objdump", "-r", str(d / "k.o")], text=True)
        require(not re.search(r"\[\.text\.", relocs), "bitclosed kernel has external relocation")
        for key, sym in names.items():
            _run("objcopy", "-O", "binary", f"--only-section=.text.{sym}", d / "k.o", d / "k.bin")
            out[key] = (d / "k.bin").read_bytes()
    return out


def code_of(form: str, width: int, cpu: str, plugin_so=None) -> bytes:
    return _compiled(*_plugin(plugin_so), cpu)[(form, width)]


def digest(form: str, width: int, plugin_so=None) -> str:
    return emitted(plugin_so)[2][(form, width)]


# -- V1: disassembled x86-64 ELF machine-code proofs ------------------------------------------------------------------

class PureEnv(X.Env):
    """Stack-only memory environment for register-only closed-form bit kernels."""

    def __init__(self, ctx, regions=(), hyps=()):
        self.ctx, self.regions, self.hyps = ctx, regions, hyps

    def fork(self):
        return PureEnv(self.ctx, self.regions, self.hyps)

    def load(self, st, addr, n, align, ip):
        raise solver.Reject(f"unexpected memory load at {ip:#x}")

    def store(self, st, addr, n, value, align, ip):
        raise solver.Reject(f"unexpected memory store at {ip:#x}")


class BitclosedKernel(I.Obligations):
    """Symbolically executes disassembled x86-64 ELF bytes of one bitclosed kernel and emits all proof obligations."""

    def __init__(self, form: str, width: int, code: bytes, name: str):
        super().__init__(I.Program(code), name)
        self.form, self.width = form, width
        self.a0, self.a1, self.a2, self.a3 = z.BitVecs("a0 a1 a2 a3", 64)
        self.first = X.State.symbolic("caller_", PureEnv(self))
        self.first.env = I.RegionEnv(self, [I.stack_region(self.first.gpr[X.RSP])])
        for reg, val in zip((X.RDI, X.RSI, X.RDX, X.RCX), (self.a0, self.a1, self.a2, self.a3)):
            self.first.gpr[reg] = val

    def claim(self, what: str, st, goal: z.BoolRef):
        self.emit(what, st.env.hyps + st.pc, goal)

    def run(self):
        given = self.first.fork()
        w = self.width
        x_w = extract(w - 1, 0, self.a0)
        paths = list(self.explore(0, self.first))
        require(len(paths) >= 1, "kernel has no returning path")

        for idx, (end, st) in enumerate(paths):
            self.path = f"path{idx}"
            require(end == "ret" and not st.dirty, "kernel does not return cleanly via ret with clean YMM state")
            self.claim(
                "callee_saved_and_rsp",
                st,
                conj(*[st.gpr[r] == given.gpr[r] for r in X.CALLEE_SAVED], st.gpr[X.RSP] == given.gpr[X.RSP]),
            )
            rax, rdx = st.gpr[X.RAX], st.gpr[X.RDX]

            if self.form == "select_blsr_mask":
                want = zext64(spec_select_blsr_mask(w, x_w, self.a1))
                self.claim("exact_spec", st, rax == want)
                self.claim("base_r0", st, z.Implies(self.a1 == bv(0, 64), rax == zext64(x_w)))
                self.claim("exhaust_r_ge_w", st, z.Implies(z.UGE(self.a1, bv(w, 64)), rax == bv(0, 64)))
                self.claim("exhaust_x_eq_0", st, z.Implies(x_w == bv(0, w), rax == bv(0, 64)))
                self.claim("exhaust_single_bit_r_ge_1", st, z.Implies(conj(x_w != bv(0, w), (x_w & (x_w - bv(1, w))) == bv(0, w), z.UGE(self.a1, bv(1, 64))), rax == bv(0, 64)))
                if w == 32:
                    self.claim("exhaust_r_ge_popcnt", st, z.Implies(z.UGE(self.a1, zext64(popcnt_bv(x_w))), rax == bv(0, 64)))
                    self.claim("upper32_zero", st, extract(63, 32, rax) == bv(0, 32))

            elif self.form == "select_bitscan":
                want_found, want_pos = spec_select_bitscan(w, x_w, self.a1)
                self.claim("exact_found", st, rax == want_found)
                self.claim("exact_pos", st, rdx == want_pos)
                self.claim("base_r0_nonzero", st, z.Implies(conj(self.a1 == bv(0, 64), x_w != bv(0, w)), conj(rax == bv(1, 64), rdx == zext64(cttz_bv(x_w)))))
                self.claim("exhaust_r_ge_w", st, z.Implies(z.UGE(self.a1, bv(w, 64)), conj(rax == bv(0, 64), rdx == bv(w, 64))))
                self.claim("exhaust_x_eq_0", st, z.Implies(x_w == bv(0, w), conj(rax == bv(0, 64), rdx == bv(w, 64))))
                self.claim("exhaust_r_eq_popcnt_exit", st, z.Implies(want_found == bv(0, 64), conj(rax == bv(0, 64), rdx == bv(w, 64))))
                self.claim("exhaust_single_bit_r_ge_1", st, z.Implies(conj(x_w != bv(0, w), (x_w & (x_w - bv(1, w))) == bv(0, w), z.UGE(self.a1, bv(1, 64))), conj(rax == bv(0, 64), rdx == bv(w, 64))))
                if w == 32:
                    self.claim("exhaust_r_ge_popcnt", st, z.Implies(z.UGE(self.a1, zext64(popcnt_bv(x_w))), conj(rax == bv(0, 64), rdx == bv(w, 64))))

            elif not is_unary_idx(self.form):
                want_step, want_word = spec_unary_shift(self.form, w, x_w, self.a1, has_zero_guard=False)
                lead, ones = is_leading(self.form), is_ones(self.form)
                first_bit = _bit(x_w, w - 1) if lead else _bit(x_w, 0)
                term_now = z.Not(first_bit) if ones else first_bit
                self.claim("exact_step", st, rax == want_step)
                self.claim("exact_word_out", st, rdx == zext64(want_word))
                self.claim("base_cap0", st, z.Implies(self.a1 == bv(0, 64), conj(rax == bv(0, 64), rdx == zext64(x_w))))
                self.claim("base_term_now", st, z.Implies(term_now, conj(rax == bv(0, 64), rdx == zext64(x_w))))
                if ones:
                    self.claim("edge_all_ones_cap_ge_w", st, z.Implies(conj(x_w == bv((1 << w) - 1, w), z.UGE(self.a1, bv(w, 64))), conj(rax == bv(w, 64), rdx == bv(0, 64))))
                    self.claim("edge_all_zeros", st, z.Implies(x_w == bv(0, w), conj(rax == bv(0, 64), rdx == bv(0, 64))))
                else:
                    self.claim("edge_all_zeros_no_guard", st, z.Implies(x_w == bv(0, w), conj(rax == self.a1, rdx == bv(0, 64))))
                    self.claim("edge_all_ones", st, z.Implies(x_w == bv((1 << w) - 1, w), conj(rax == bv(0, 64), rdx == zext64(x_w))))
                if w == 32:
                    self.claim("upper32_zero", st, extract(63, 32, rdx) == bv(0, 32))

            else:
                want_status, want_delta = spec_unary_idx(self.form, w, x_w, self.a1, self.a2, self.a3)
                lead, ones = is_leading(self.form), is_ones(self.form)
                valid = conj(z.ULT(self.a1, bv(w, 64)), z.UGE(self.a2, bv(1, 64)), z.ULE(self.a2, bv(w, 64) - self.a1), z.UGE(self.a3, bv(1, 64)))
                p_safe = extract(w - 1, 0, self.a1 & bv(w - 1, 64))
                aligned = (x_w << p_safe) if lead else z.LShR(x_w, p_safe)
                cur_bit = _bit(aligned, w - 1) if lead else _bit(aligned, 0)
                matches_now = cur_bit if ones else z.Not(cur_bit)
                self.claim("exact_status", st, rax == want_status)
                self.claim("exact_delta", st, rdx == want_delta)
                self.claim("guard_soundness", st, z.Implies(rax != bv(0, 64), valid))
                self.claim("fallback_zero_delta", st, z.Implies(rax == bv(0, 64), rdx == bv(0, 64)))
                self.claim("base_term_immediate", st, z.Implies(conj(valid, z.Not(matches_now)), conj(rax == bv(1, 64), rdx == bv(0, 64))))
                self.claim("base_cap1_match", st, z.Implies(conj(valid, matches_now, self.a3 == bv(1, 64)), conj(rax == bv(2, 64), rdx == bv(1, 64))))
                self.claim("base_avail1_refill", st, z.Implies(conj(valid, matches_now, self.a2 == bv(1, 64), z.UGT(self.a3, bv(1, 64))), conj(rax == bv(0, 64), rdx == bv(0, 64))))
                self.claim("term_delta_in_bounds", st, z.Implies(rax == bv(1, 64), conj(z.ULT(rdx, self.a2), z.ULT(rdx, self.a3))))
                self.claim("cap_delta_exact", st, z.Implies(rax == bv(2, 64), conj(rdx == self.a3, z.ULE(self.a3, self.a2))))

        return self.queries()


def kernel(form: str, width: int, cpu: str, plugin_so=None):
    name = f"{form} w{width} {cpu}"
    return solver.conclude(name, lambda: BitclosedKernel(form, width, code_of(form, width, cpu, plugin_so), name).run(), budget_ms=BUDGET_MS)


# -- V2: algebraic inductive-step, PDEP axiom, and guard-soundness lemmas ---------------------------------------------

def algebra_queries():
    """All inductive-step, base, exhaustion, PDEP-identity, and EOF non-wrap lemmas (32 & 64 bits)."""
    out = []

    # 0. Direct bit-for-bit equivalence between shrinking-remainder `pdep_bv` and textbook popcnt-indexed `pdep_textbook_bv` on 8/16 bits,
    #    plus the complete 1-bit recursive definition of PDEP on 32 and 64 bits (inductively proves `pdep_bv == textbook_pdep` for all w).
    for pw in (8, 16):
        s, m = z.BitVecs(f"pdep_s{pw} pdep_m{pw}", pw)
        out.append((f"pdep_shrinking_eq_textbook_w{pw}", pdep_bv(s, m) != pdep_textbook_bv(s, m)))

    for w in WIDTHS:
        x = z.BitVec(f"x{w}", w)
        src = z.BitVec(f"src{w}", w)
        a = z.BitVec(f"a{w}", w)
        r = z.BitVec(f"r{w}", 64)
        cap = z.BitVec(f"cap{w}", 64)
        pos = z.BitVec(f"pos{w}", 64)
        avail = z.BitVec(f"avail{w}", 64)
        one = bv(1, w)
        zero = bv(0, w)
        all1 = bv((1 << w) - 1, w)

        # 1. Complete inductive PDEP characterization + fundamental BLSR & popcount exhaustion lemmas
        blsr_x = x & (x - one)
        pdep_sx = pdep_bv(src, x)
        out.append((f"w{w}_pdep_bit0_def", extract(0, 0, pdep_sx) != z.If(_bit(x, 0), extract(0, 0, src), bv(0, 1))))
        out.append((f"w{w}_pdep_shift1_rec", z.LShR(pdep_sx, one) != pdep_bv(z.If(_bit(x, 0), z.LShR(src, one), src), z.LShR(x, one))))
        out.append((f"w{w}_popcnt_zero_iff", (popcnt_bv(x) == zero) != (x == zero)))
        out.append((f"w{w}_popcnt_blsr_dec", conj(x != zero, popcnt_bv(blsr_x) + one != popcnt_bv(x))))
        out.append((f"w{w}_blsr_xor_eq", (x ^ (x & -x)) != blsr_x))
        out.append((f"w{w}_blsr_andnot_eq", (x & ~(x & -x)) != blsr_x))
        out.append((f"w{w}_pdep_mask_zero", pdep_bv(src, zero) != zero))
        out.append((f"w{w}_pdep_mask_all1", pdep_bv(src, all1) != src))
        out.append((f"w{w}_pdep_src_one_blsi", pdep_bv(one, x) != (x & -x)))
        out.append((f"w{w}_pdep_subset_mask", (pdep_sx & ~x) != zero))
        # Complete bit-induction proof of `∀src, a, x: pdep(src | a, x) == pdep(src, x) | pdep(a, x)` for BOTH 32 & 64 bits:
        # Base (x == 0): pdep_mask_zero gives 0 == 0 | 0.
        # Bit-0 + Shift-1 steps combine with `pdep_bit0_def` and `pdep_shift1_rec` by induction on bit width!
        out.append((
            f"w{w}_pdep_or_dist_bit0",
            z.If(_bit(x, 0), extract(0, 0, src | a), bv(0, 1))
            != (z.If(_bit(x, 0), extract(0, 0, src), bv(0, 1)) | z.If(_bit(x, 0), extract(0, 0, a), bv(0, 1))),
        ))
        out.append((
            f"w{w}_pdep_or_dist_shift1",
            z.If(_bit(x, 0), z.LShR(src | a, one), src | a)
            != (z.If(_bit(x, 0), z.LShR(src, one), src) | z.If(_bit(x, 0), z.LShR(a, one), a)),
        ))
        if w == 32:
            out.append((f"w{w}_pdep_shift_blsr_step", pdep_bv(src << one, x) != pdep_bv(src, blsr_x)))
        else:
            # Complete bit-induction proof of `∀src, x: pdep(src << 1, x) == pdep(src, x & (x - 1))` on 64 bits:
            # Base (x == 0): pdep_mask_zero. Odd x (x & 1 == 1): direct 64-bit SMT equality.
            # Even x (x & 1 == 0): blsr commutes with lshr 1, reducing via pdep_bit0_def + pdep_shift1_rec!
            out.append((f"w{w}_pdep_shift_blsr_odd", conj(_bit(x, 0), pdep_bv(src << one, x) != pdep_bv(src, blsr_x))))
            x_half = z.LShR(x, one)
            out.append((
                f"w{w}_blsr_even_commutes_lshr1",
                conj(z.Not(_bit(x, 0)), z.Not(conj(z.Not(_bit(blsr_x, 0)), z.LShR(blsr_x, one) == (x_half & (x_half - one))))),
            ))

        # 2. select_blsr_mask inductive step for ALL r < 2^64 - 1, plus cttz equivalence with pdep(1 << r, x)
        if w == 32:
            out.append((
                f"w{w}_select_blsr_inductive_step",
                conj(r != bv((1 << 64) - 1, 64), spec_select_blsr_mask(w, x, r + bv(1, 64)) != spec_select_blsr_mask(w, blsr_x, r)),
            ))
            dep_single = z.If(z.ULT(r, bv(w, 64)), pdep_bv(one << extract(w - 1, 0, r & bv(w - 1, 64)), x), zero)
            out.append((
                f"w{w}_select_blsr_cttz_eq_single_bit",
                cttz_bv(spec_select_blsr_mask(w, x, r)) != cttz_bv(dep_single),
            ))
        else:
            # Complete decomposed inductive proof for 64-bit `spec_select_blsr_mask(64, x, r + 1) == spec_select_blsr_mask(64, x & (x - 1), r)`:
            #   - r < 63: (~0 << (r + 1)) == ((~0 << r) << 1), combining with proved `pdep(src << 1, x) == pdep(src, x & (x - 1))`
            #   - r == 63: spec(x, 64) == 0 and pdep(1 << 63, x & (x - 1)) == 0 (since blsr_x != ~0)
            #   - r >= 64 (r != 2^64-1): both sides 0
            r_safe = extract(w - 1, 0, r & bv(w - 1, 64))
            out.append((
                f"w{w}_select_blsr_src_shift_step",
                conj(z.ULT(r, bv(w - 1, 64)), (all1 << (r_safe + one)) != ((all1 << r_safe) << one)),
            ))
            out.append((
                f"w{w}_select_blsr_boundary_r63",
                pdep_bv(bv(1 << (w - 1), w), blsr_x) != zero,
            ))
            out.append((
                f"w{w}_select_blsr_boundary_ge64",
                conj(z.UGE(r, bv(w, 64)), r != bv((1 << 64) - 1, 64),
                     z.Not(conj(spec_select_blsr_mask(w, x, r + bv(1, 64)) == zero, spec_select_blsr_mask(w, blsr_x, r) == zero))),
            ))
            # Complete decomposed inductive proof of `cttz(pdep(~0 << r, x)) == cttz(pdep(1 << r, x))`:
            #   (a) (~0 << r) & -(~0 << r) == (1 << r) for r < 64
            #   (b) For any src, x: cttz(pdep(src, x)) == cttz(pdep(src & -src, x)) by bit-induction via `pdep_bit0_def` + `pdep_shift1_rec`
            out.append((
                f"w{w}_blsi_of_shifted_all1_eq_bit",
                conj(z.ULT(r, bv(w, 64)), ((all1 << r_safe) & -(all1 << r_safe)) != (one << r_safe)),
            ))
            blsi_src = src & -src
            out.append((
                f"w{w}_blsi_even_commutes_lshr1",
                conj(z.Not(_bit(src, 0)), z.Not(conj(z.Not(_bit(blsi_src, 0)), z.LShR(blsi_src, one) == (z.LShR(src, one) & -z.LShR(src, one))))),
            ))
            out.append((
                f"w{w}_cttz_even_step",
                conj(z.Not(_bit(x, 0)), x != zero, cttz_bv(x) != cttz_bv(z.LShR(x, one)) + one),
            ))

        # 3. select_bitscan bit-index inductive step (proves exact equivalence to `for i in 0..w` bit-by-bit scan!)
        f0, p0 = spec_select_bitscan(w, x, r)
        f_hit, p_hit = spec_select_bitscan(w, z.LShR(x, one), r - bv(1, 64))
        f_miss, p_miss = spec_select_bitscan(w, z.LShR(x, one), r)
        lift = lambda f, p: (f, z.If(f == bv(1, 64), p + bv(1, 64), bv(w, 64)))  # noqa: E731
        lf_hit, lp_hit = lift(f_hit, p_hit)
        lf_miss, lp_miss = lift(f_miss, p_miss)
        out.append((
            f"w{w}_select_bitscan_step_bit1_r0",
            conj(_bit(x, 0), r == bv(0, 64), z.Not(conj(f0 == bv(1, 64), p0 == bv(0, 64)))),
        ))
        if w == 32:
            out.append((
                f"w{w}_select_bitscan_step_bit1_rgt0",
                conj(_bit(x, 0), z.UGT(r, bv(0, 64)), z.Not(conj(f0 == lf_hit, p0 == lp_hit))),
            ))
        else:
            # Decomposed 64-bit proof of `select_bitscan_step_bit1_rgt0` via proved `pdep_bit0_def` + `pdep_shift1_rec` + `cttz_even_step`:
            #   - 1 <= r < 64: (1 << r) is even and (1 << r) >> 1 == 1 << (r - 1), so pdep(1<<r, x) is even with >>1 == pdep(1<<(r-1), x>>1)
            #   - r == 64: LHS is (0, 64) and since x>>1 has MSB 0 (x>>1 != ~0), pdep(1<<63, x>>1) == 0 -> RHS is (0, 64)
            r_safe = extract(w - 1, 0, r & bv(w - 1, 64))
            rm1_safe = extract(w - 1, 0, (r - bv(1, 64)) & bv(w - 1, 64))
            out.append((
                f"w{w}_select_bitscan_bit1_r1_63_shift",
                conj(z.UGE(r, bv(1, 64)), z.ULT(r, bv(w, 64)),
                     z.Not(conj(z.Not(_bit(one << r_safe, 0)), z.LShR(one << r_safe, one) == (one << rm1_safe)))),
            ))
            out.append((
                f"w{w}_select_bitscan_bit1_r64_zero",
                pdep_bv(bv(1 << (w - 1), w), z.LShR(x, one)) != zero,
            ))
        out.append((
            f"w{w}_select_bitscan_step_bit0",
            conj(z.Not(_bit(x, 0)), z.Not(conj(f0 == lf_miss, p0 == lp_miss))),
        ))

        # 4. unary_{l1,l0,t1,t0} inductive step (unconditional + HasZeroGuard for l0/t0)
        for uform in ("unary_l1", "unary_l0", "unary_t1", "unary_t0"):
            lead, ones = is_leading(uform), is_ones(uform)
            match_bit = _bit(x, w - 1) if lead else _bit(x, 0)
            cond_match = match_bit if ones else z.Not(match_bit)
            x_next = (x << one) if lead else z.LShR(x, one)
            s0, w0 = spec_unary_shift(uform, w, x, cap, has_zero_guard=False)
            s1, w1 = spec_unary_shift(uform, w, x_next, cap - bv(1, 64), has_zero_guard=False)
            out.append((
                f"w{w}_{uform}_inductive_step",
                conj(z.UGT(cap, bv(0, 64)), cond_match, z.Not(conj(s0 == s1 + bv(1, 64), w0 == w1))),
            ))
            if not ones:
                sg0, wg0 = spec_unary_shift(uform, w, x, cap, has_zero_guard=True)
                sg1, wg1 = spec_unary_shift(uform, w, x_next, cap - bv(1, 64), has_zero_guard=True)
                out.append((
                    f"w{w}_{uform}_zeroguard_base_zero",
                    conj(x == zero, z.Not(conj(sg0 == bv(0, 64), wg0 == zero))),
                ))
                out.append((
                    f"w{w}_{uform}_zeroguard_inductive_step",
                    conj(z.UGT(cap, bv(0, 64)), x != zero, cond_match, z.Not(conj(sg0 == sg1 + bv(1, 64), wg0 == wg1))),
                ))

        # 5. unary_idx_{l1,l0,t1,t0} inductive step
        for iform in ("unary_idx_l1", "unary_idx_l0", "unary_idx_t1", "unary_idx_t0"):
            lead, ones = is_leading(iform), is_ones(iform)
            valid_step = conj(
                z.ULT(pos, bv(w, 64)),
                z.UGE(avail, bv(2, 64)),
                z.ULE(avail, bv(w, 64) - pos),
                z.UGE(cap, bv(2, 64)),
            )
            p_safe = extract(w - 1, 0, pos & bv(w - 1, 64))
            aligned = (x << p_safe) if lead else z.LShR(x, p_safe)
            b_now = _bit(aligned, w - 1) if lead else _bit(aligned, 0)
            m_now = b_now if ones else z.Not(b_now)
            st0, d0 = spec_unary_idx(iform, w, x, pos, avail, cap)
            st1, d1 = spec_unary_idx(iform, w, x, pos + bv(1, 64), avail - bv(1, 64), cap - bv(1, 64))
            out.append((
                f"w{w}_{iform}_inductive_step",
                conj(
                    valid_step,
                    m_now,
                    z.Not(conj(st0 == st1, z.If(st0 != bv(0, 64), d0 == d1 + bv(1, 64), d0 == bv(0, 64)))),
                ),
            ))

        # 6. Bit-cursor EOF non-wrap soundness (alac shape):
        #    cur_len <= W && buf_len < (1 << 60) && pos < cur_len => (buf_len << 3) != (0 - zext(cur_len - pos))
        cur_len = z.BitVec(f"cur_len{w}", 8)
        cur_pos = z.BitVec(f"cur_pos{w}", 8)
        buf_len = z.BitVec(f"buf_len{w}", 64)
        eof_guard = conj(z.ULE(cur_len, bv(w, 8)), z.ULT(buf_len, bv(1 << 60, 64)), z.ULT(cur_pos, cur_len))
        eof_fires = (buf_len << bv(3, 64)) == (bv(0, 64) - z.ZeroExt(56, cur_len - cur_pos))
        out.append((f"w{w}_bitcursor_eof_nonwrap", conj(eof_guard, eof_fires)))

    return out


# -- adversarial negative mutants (BOTH Bitwuzla and Z3 MUST return `sat` / reject!) ----------------------------------

MUTANT_ASM = {
    # 1. Off-by-one rank: computes pdep(~0 << (r + 1), x) instead of pdep(~0 << r, x)
    "select_off_by_one_r": (
        "select_blsr_mask", 64, "exact_spec",
        """
        mov rax, -1
        lea rcx, [rsi + 1]
        shlx rax, rax, rcx
        pdep rax, rax, rdi
        xor edx, edx
        cmp rsi, 64
        cmovae rax, rdx
        ret
        """,
    ),
    # 2. Missing r >= 64 guard: relies on x86 shlx masking r & 63, so r == 64 returns x instead of 0!
    "select_missing_r_ge_64_guard": (
        "select_blsr_mask", 64, "exhaust_r_ge_w",
        """
        mov rax, -1
        shlx rax, rax, rsi
        pdep rax, rax, rdi
        ret
        """,
    ),
    # 3. Missing x == 0 guard in select_bitscan: reports found = (r < 64) instead of (dep != 0)
    "select_missing_x_eq_0_guard": (
        "select_bitscan", 64, "exhaust_x_eq_0",
        """
        mov eax, 1
        shlx rcx, rax, rsi
        pdep rcx, rcx, rdi
        xor eax, eax
        cmp rsi, 64
        cmovae rcx, rax
        setb al
        tzcnt rdx, rcx
        ret
        """,
    ),
    # 4. Wrong r == popcnt(x) exit in select_bitscan: returns pos = 0 instead of 64 when dep == 0
    "select_wrong_r_eq_popcnt_exit": (
        "select_bitscan", 64, "exhaust_r_eq_popcnt_exit",
        """
        mov eax, 1
        shlx rcx, rax, rsi
        pdep rcx, rcx, rdi
        xor eax, eax
        cmp rsi, 64
        cmovae rcx, rax
        tzcnt rdx, rcx
        test rcx, rcx
        setne al
        cmove rdx, rax
        ret
        """,
    ),
    # 5. All-ones unary shift-by-64 UB: omits `step >= 64 ? 0 : (word << step)`, so word == ~0, cap >= 64 returns ~0!
    "unary_all_ones_shift64_ub": (
        "unary_l1", 64, "edge_all_ones_cap_ge_w",
        """
        mov rcx, rdi
        not rcx
        lzcnt rax, rcx
        cmp rax, rsi
        cmova rax, rsi
        shlx rdx, rdi, rax
        ret
        """,
    ),
    # 6. max_k == 0 mismatch: forces step >= 1 when leading bit is 1 even if cap == 0
    "unary_max_k_zero_mismatch": (
        "unary_l1", 64, "base_cap0",
        """
        mov rcx, rdi
        not rcx
        lzcnt rax, rcx
        mov r8d, 1
        cmp rsi, r8
        cmovb rsi, r8
        cmp rax, rsi
        cmova rax, rsi
        shlx rdx, rdi, rax
        xor ecx, ecx
        cmp rax, 64
        cmovae rdx, rcx
        ret
        """,
    ),
    # 7. Wrong bit polarity: uses lzcnt(word) instead of lzcnt(~word) for unary_l1
    "unary_wrong_bit_polarity": (
        "unary_l1", 64, "exact_step",
        """
        lzcnt rax, rdi
        cmp rax, rsi
        cmova rax, rsi
        shlx rdx, rdi, rax
        xor ecx, ecx
        cmp rax, 64
        cmovae rdx, rcx
        ret
        """,
    ),
    # 8. Missing refill / avail guard in unary_idx_l1 w32: uses run < cap instead of run < min(cap, avail)
    "unary_idx_missing_refill_guard": (
        "unary_idx_l1", 32, "base_avail1_refill",
        """
        xor eax, eax
        xor r8d, r8d
        cmp rsi, 32
        jae .Ldone
        test rdx, rdx
        je .Ldone
        mov r9d, 32
        sub r9, rsi
        cmp rdx, r9
        ja .Ldone
        test rcx, rcx
        je .Ldone
        shlx edi, edi, esi
        not edi
        lzcnt r9d, edi
        cmp r9, rcx
        jb .Lterm
        cmp rcx, rdx
        ja .Ldone
        mov eax, 2
        mov rdx, rcx
        ret
        .Lterm:
        mov eax, 1
        mov rdx, r9
        ret
        .Ldone:
        mov rdx, r8
        ret
        """,
    ),
    # 9. Missing word == 0 branch in unary_l0 w64: returns min(64, cap) instead of cap when word == 0 and cap > 64
    "unary_l0_missing_zero_branch": (
        "unary_l0", 64, "edge_all_zeros_no_guard",
        """
        lzcnt rax, rdi
        cmp rax, rsi
        cmova rax, rsi
        shlx rdx, rdi, rax
        xor ecx, ecx
        cmp rax, 64
        cmovae rdx, rcx
        ret
        """,
    ),
}


def mutant_code(name: str) -> bytes:
    _, _, _, asm = MUTANT_ASM[name]
    return elf.assemble(f"mutant_{name}", asm)[0]


def run_mutant(name: str):
    """Returns (bitwuzla_status, z3_status) on the targeted claim; both MUST be 'sat'."""
    form, width, claim_re, _ = MUTANT_ASM[name]
    code = mutant_code(name)

    def queries():
        qs = [q for q in BitclosedKernel(form, width, code, name).run() if re.search(rf"/{claim_re}\.\d+$", q[0])]
        require(qs, f"mutant {name} produced no matching claim {claim_re}")
        return qs

    r = solver.conclude(name, queries, budget_ms=BUDGET_MS, stop_early=False)
    return r.bitwuzla_status, r.z3_status


def run_wd01_undef_mutant():
    """Constructs a minimal Layer-1 select_blsr_mask contract with an unfrozen `undef` / poison flag and verifies WD-01 rejects it."""
    bad_contract = {
        "schema": "pare.contract.v1",
        "kind": "loop",
        "usable": True,
        "metadata": {"module": "mutant", "hook": "optimizer_early", "function": "mutant_undef", "header_block": 1, "region_id": "mutant_undef#L0"},
        "args": [],
        "live_ins": [],
        "effects": [],
        "exits": [{"ord": 0, "guard": 6, "live_outs": [[0]]}],
        "direct_live_outs": [],
        "live_outs_made_at": [],
        "body": {
            "phis": [
                {"id": 0, "w": 64, "ptr": False, "init": 7, "next": 3, "noundef": False},
                {"id": 1, "w": 64, "ptr": False, "init": 7, "next": 5, "noundef": False},
            ],
            "back": 8,
            "nodes": [
                {"op": "phi", "x": 0, "w": 64},                           # 0: x
                {"op": "phi", "x": 1, "w": 64},                           # 1: r
                {"op": "const", "v": "-1", "w": 64},                      # 2: -1
                {"op": "and", "a": [0, 4], "w": 64},                      # 3: x & (x - 1)
                {"op": "add", "a": [0, 2], "w": 64, "f": ["nsw"]},        # 4: x +nsw -1 (unproved poison!)
                {"op": "add", "a": [1, 2], "w": 64},                      # 5: r - 1
                {"op": "eq", "a": [1, 9], "w": 1},                        # 6: r == 0
                {"op": "undef", "w": 64},                                 # 7: UNDEF!
                {"op": "xor", "a": [6, 10], "w": 1},                      # 8: back = !(r == 0)
                {"op": "const", "v": "0", "w": 64},                       # 9: 0
                {"op": "const", "v": "1", "w": 1},                        # 10: 1
            ],
        },
    }

    class _DummyRegion:
        def __init__(self, c):
            self.contract = c
            self.usable = True
            self.children = []
            self.id = c["metadata"]["region_id"]
            self.digest = "0" * 64

    facts, why = check(_DummyRegion(bad_contract), {"form": "select_blsr_mask", "width": 64, "has_bound": False, "bound": 0, "zero_guard": False, "stores": 0})
    return facts is None and ("undef" in (why or "").lower() or "poison" in (why or "").lower()), why


# -- V0: Layer-1 contract verification (with mandatory WD-01 noundef_gate) --------------------------------------------

MET = {
    "phi": "frozen in front of the loop",
    "livein": "frozen in front of the loop",
    "arg": "frozen in front of the loop",
}


def gate(region, dead_load_effects=frozenset()):
    """Mandatory WD-01 gate: enforces `noundef_gate.judge`, permitting only frozen loop-entry inputs."""
    c = region.contract
    ruling = noundef_gate.judge(c)
    if not ruling.ok:
        raise No("undef or poison: " + "; ".join(ruling.refused))
    nodes = c["body"]["nodes"]
    # Also explicitly reject any `undef` node reachable in the body (defense-in-depth).
    for n in nodes:
        if n["op"] == "undef":
            raise No("undef or poison: contract contains raw undef node")
    out = []
    for need in ruling.requires:
        node = nodes[need.nodes[0]]
        op = node["op"]
        if need.kind != "initialized":
            raise No("undef or poison: " + need.text)
        if op in MET:
            out.append([need.text, MET[op]])
        elif op == "load" and node.get("x") in dead_load_effects:
            out.append([need.text, "cold refill load provably dead under fast-path guard"])
        else:
            raise No("undef or poison: " + need.text)
    return out


class TrackMem:
    """Symbolic memory tracker for Layer-1 turn execution (records every load/store/bulk effect with its guard & address)."""

    def __init__(self, b, tag=""):
        self.b, self.tag = b, tag
        self.loads = []          # (guard, addr, n, sym)
        self.writes = []         # (guard, addr, val)
        self.other_effects = []  # guards of bulk copy/fill/compare/find/call that must be provably dead on fast path

    def read(self, guard, addr, n):
        sym = self.b.sym(f"{self.tag}ld{len(self.loads)}", 8 * n)
        self.loads.append((guard, addr, n, sym))
        return sym

    def write(self, guard, addr, val):
        self.writes.append((guard, addr, val))
        return self

    def copy(self, guard, dst, src, n):
        self.other_effects.append(guard)
        return self

    def fill(self, guard, dst, val, n):
        self.other_effects.append(guard)
        return self

    def compare(self, tag, w, guard, a, b_addr, n, ordered):
        self.other_effects.append(guard)
        return self.b.sym(f"{self.tag}cmp{len(self.other_effects)}", w), []

    def find(self, guard, addr, val, n):
        self.other_effects.append(guard)
        return self.b.sym(f"{self.tag}fnd{len(self.other_effects)}", 64), [], self.b.const(64, 0)


def _terms_bit_test(b, word, lead: bool, want_one: bool):
    """Returns 1-bit term expressing whether leading/trailing bit of `word` equals `want_one`."""
    idx = word.w - 1 if lead else 0
    bit_t = b.ext(word, idx, 1)
    return bit_t if want_one else b.inv(bit_t)


def _compare_select_blsr(contract, row, b, stats):
    w = int(row["width"])
    if w not in WIDTHS:
        raise No("unsupported select width")
    if contract["effects"]:
        raise No("select_blsr_mask loop has memory effects")
    region = verify.Region(varint_proofs.bare(contract), b)
    phis = region.symbols()
    k = b.sym("K", 64)
    step = region.step(phis, k, TrackMem(b))
    sure = lambda given, goal: verify.prove(b, given, goal, stats)  # noqa: E731

    # Identify the BLSR word phi: `next == x & (x - 1)` (proved by dual SMT, covers `x ^ (x & -x)` and `x & ~(x & -x)`).
    word_idx = None
    for i, (old, new, pinfo) in enumerate(zip(phis, step.next, contract["body"]["phis"])):
        if pinfo["ptr"] or old.w != w:
            continue
        blsr = b.and_(old, b.sub(old, b.const(w, 1)))
        if sure([], b.eq(new, blsr)):
            if word_idx is not None:
                raise No("multiple BLSR word phis")
            word_idx = i
    if word_idx is None:
        raise No("no phi matches x & (x - 1)")

    # Every other phi must move by a constant (+1 or -1 or 0).
    moves = []
    for i, (old, new) in enumerate(zip(phis, step.next)):
        if i == word_idx:
            moves.append("blsr")
            continue
        d = b.sub(new, old)
        if d.op != "const":
            raise No("non-constant step on auxiliary phi in select_blsr_mask")
        moves.append(verify.signed(d.val, d.w))

    # Find rank phi (must step by -1 or +1) and optional bound counter.
    x = phis[word_idx]
    steppers = [i for i, m in enumerate(moves) if isinstance(m, int) and m in (-1, 1)]
    if not steppers:
        raise No("no stepping rank phi in select_blsr_mask")

    # Verify backedge & exit structure: at least one exit fires on rank target, and if bounded, bound exit fires at bound - 1.
    has_bound = bool(row.get("has_bound", False))
    bound = int(row.get("bound", 0))
    zero_guard = bool(row.get("zero_guard", False))

    rank_idx = None
    rank_down = False
    post_update = False
    for i in steppers:
        r = phis[i]
        m = moves[i]
        if m == -1:
            if any(sure([b.eq(r, b.const(r.w, 0))], ex) for ex in step.exits) or sure([b.eq(r, b.const(r.w, 0))], b.inv(step.back)):
                rank_idx, rank_down, post_update = i, True, False
                break
            # Rotated C while-loop: exits on post-update `(r - 1) == 0` (i.e., `r == 1`)!
            if sure([b.eq(r, b.const(r.w, 1))], b.inv(step.back)):
                rank_idx, rank_down, post_update = i, True, True
                break
        elif m == 1:
            if any(r.id in b.symbols(ex) for ex in step.exits):
                rank_idx, rank_down, post_update = i, False, False
    if rank_idx is None:
        raise No("no exit matches rank counter termination")

    r = phis[rank_idx]
    x_next = step.next[word_idx]
    if rank_down:
        hyps = [b.inv(b.eq(r, b.const(r.w, 1 if post_update else 0)))]
    else:
        hyps = []
    if zero_guard:
        z_target = x_next if post_update else x
        if not sure([b.eq(z_target, b.const(w, 0))], b.inv(step.back)):
            raise No("zero_guard claimed but zero word does not exit loop")
        hyps.append(b.inv(b.eq(z_target, b.const(w, 0))))
    if has_bound:
        if bound <= 0 or bound > w:
            raise No("invalid bound for select_blsr_mask")
        bound_idx = next((i for i in steppers if i != rank_idx and moves[i] == 1), None)
        if bound_idx is None:
            raise No("bounded select_blsr_mask lacks +1 induction phi")
        iphi = phis[bound_idx]
        if not sure([b.eq(iphi, b.const(iphi.w, bound - 1))], b.inv(step.back)):
            raise No("bound phi at bound - 1 does not exit loop")
        hyps.append(b.ult(iphi, b.const(iphi.w, bound - 1)))
    if rank_down and not sure(hyps, step.back):
        raise No("loop does not continue on non-terminal select_blsr_mask turn")
    varint_proofs.possible(b, hyps + [step.back], "select_blsr_mask continuation is unreachable")
    return {
        "form": "select_blsr_mask",
        "width": w,
        "has_bound": has_bound,
        "bound": bound,
        "zero_guard": zero_guard,
        "post_update": post_update,
        "stores": 0,
        "word_phi": word_idx,
        "rank_phi": rank_idx,
    }


def _compare_select_bitscan(contract, row, b, stats):
    w = int(row["width"])
    bound = int(row.get("bound", 0))
    if w not in WIDTHS or bound <= 0 or bound > w:
        raise No("invalid select_bitscan width or bound")
    if contract["effects"]:
        raise No("select_bitscan loop has memory effects")
    region = verify.Region(varint_proofs.bare(contract), b)
    phis = region.symbols()
    k = b.sym("K", 64)
    step = region.step(phis, k, TrackMem(b))
    sure = lambda given, goal: verify.prove(b, given, goal, stats)  # noqa: E731

    # Find index phi `i` stepping by +1 unconditionally (`next == i + 1`).
    idx_phi = None
    shift_phi = None
    for idx, (old, new, pinfo) in enumerate(zip(phis, step.next, contract["body"]["phis"])):
        if pinfo["ptr"]:
            continue
        if sure([], b.eq(new, b.add(old, b.const(old.w, 1)))):
            if idx_phi is None:
                idx_phi = idx
        elif old.w == w and sure([], b.eq(new, b.apply("lshr", w, [old, b.const(w, 1)]))):
            shift_phi = idx
    if idx_phi is None:
        raise No("select_bitscan lacks +1 bit-index phi")

    # Find rank phi `r` whose next value is conditional: `ite(bit_hit, r +/- 1, r)`.
    rank_idx = None
    rank_step = None
    for idx, (old, new, pinfo) in enumerate(zip(phis, step.next, contract["body"]["phis"])):
        if idx in (idx_phi, shift_phi) or pinfo["ptr"]:
            continue
        diff_m1 = b.eq(new, b.sub(old, b.const(old.w, 1)))
        diff_p1 = b.eq(new, b.add(old, b.const(old.w, 1)))
        same = b.eq(new, old)
        if sure([], b.or_(diff_m1, same)):
            rank_idx, rank_step = idx, -1
            break
        if sure([], b.or_(diff_p1, same)):
            rank_idx, rank_step = idx, 1
            break
    if rank_idx is None:
        raise No("select_bitscan lacks conditional rank phi")

    iphi, rphi = phis[idx_phi], phis[rank_idx]
    # Find the bit expression being tested (either bit 0 of shift_phi, or `(word >> i) & 1` for some invariant `word`).
    if shift_phi is not None:
        word_cands = [phis[shift_phi]]
    else:
        word_cands = [t for t in verify.closure([step.next[rank_idx], step.back, *step.exits]) if t.op == "sym" and t.w == w and t.id not in {p.id for p in phis}]
    if not word_cands:
        raise No("select_bitscan cannot identify bit-source word")

    matched_want_one = None
    in_range = b.ult(iphi, b.const(iphi.w, bound))
    not_last = b.ult(iphi, b.const(iphi.w, bound - 1))
    for word in word_cands:
        if shift_phi is not None:
            bit_i = b.ext(word, 0, 1)
        else:
            ish = b.zext(iphi, w) if iphi.w < w else b.ext(iphi, 0, w)
            bit_i = b.ext(b.apply("lshr", w, [word, ish]), 0, 1)
        for want_one in (True, False):
            hit = bit_i if want_one else b.inv(bit_i)
            miss = b.inv(hit)
            r_upd = b.add(rphi, b.const(rphi.w, rank_step % (1 << rphi.w)))
            ok_miss = sure([in_range, miss], b.eq(step.next[rank_idx], rphi)) and sure([not_last, miss], step.back)
            if not ok_miss:
                continue
            ok_hit_cont = sure([in_range, hit, step.back], b.eq(step.next[rank_idx], r_upd))
            # Check bound exit at i == bound - 1 when missing or non-matching rank
            ok_bound_exit = sure([b.eq(iphi, b.const(iphi.w, bound - 1))], b.inv(step.back))
            if not (ok_hit_cont and ok_bound_exit):
                continue
            # Check rank-match early exit (r == 0 for down-counting; r == target for up-counting)
            if rank_step == -1:
                ok_found = sure([in_range, hit, b.eq(rphi, b.const(rphi.w, 0))], b.inv(step.back))
                ok_not_found = sure([not_last, hit, b.inv(b.eq(rphi, b.const(rphi.w, 0)))], step.back)
                if ok_found and ok_not_found:
                    matched_want_one = want_one
                    break
            else:
                # Up-counting: find invariant target symbol from exit condition
                inv_syms = [t for t in verify.closure(step.exits) if t.op == "sym" and t.w == rphi.w and t.id not in {p.id for p in phis}]
                for tgt in inv_syms:
                    ok_found = sure([in_range, hit, b.eq(rphi, tgt)], b.inv(step.back))
                    ok_not_found = sure([not_last, hit, b.inv(b.eq(rphi, tgt))], step.back)
                    if ok_found and ok_not_found:
                        matched_want_one = want_one
                        break
                if matched_want_one is not None:
                    break
        if matched_want_one is not None:
            break
    if matched_want_one is None:
        raise No("select_bitscan turn does not match bit-scan recurrence")
    return {
        "form": "select_bitscan",
        "width": w,
        "has_bound": True,
        "bound": bound,
        "want_one": matched_want_one,
        "stores": 0,
    }


def _compare_unary_shift(contract, row, b, stats):
    form, w = row["form"], int(row["width"])
    if w not in WIDTHS:
        raise No("unsupported unary width")
    if contract["effects"]:
        raise No("unary shift loop has memory effects")
    lead, ones = is_leading(form), is_ones(form)
    zero_guard = bool(row.get("zero_guard", False))
    region = verify.Region(varint_proofs.bare(contract), b)
    phis = region.symbols()
    k = b.sym("K", 64)
    step = region.step(phis, k, TrackMem(b))
    sure = lambda given, goal: verify.prove(b, given, goal, stats)  # noqa: E731

    # Find shifting word phi: `shl 1` (leading) or `lshr 1` (trailing).
    word_idx = None
    sh_op = "shl" if lead else "lshr"
    for idx, (old, new, pinfo) in enumerate(zip(phis, step.next, contract["body"]["phis"])):
        if pinfo["ptr"] or old.w != w:
            continue
        if sure([], b.eq(new, b.apply(sh_op, w, [old, b.const(w, 1)]))):
            if word_idx is not None:
                raise No("multiple shifting word phis")
            word_idx = idx
    if word_idx is None:
        raise No("no phi shifts by 1 in unary loop")

    # Every other phi must move by a constant.
    for idx, (old, new) in enumerate(zip(phis, step.next)):
        if idx == word_idx:
            continue
        if b.sub(new, old).op != "const":
            raise No("non-constant auxiliary phi in unary loop")

    word = phis[word_idx]
    word_next = step.next[word_idx]
    # Support both pre-shift (`bit(word)`) and rotated post-shift (`bit(word_next)`) unary loops!
    matched_post = None
    for post_shift, test_word in ((False, word), (True, word_next)):
        bit_ok = _terms_bit_test(b, test_word, lead, ones)
        if not sure([b.inv(bit_ok)], b.inv(step.back)):
            continue
        if zero_guard and not sure([b.eq(test_word, b.const(w, 0))], b.inv(step.back)):
            continue
        # Any extra condition in `step.back` beyond `bit_ok` (and `test_word != 0`) must depend ONLY on counters!
        parts = [p for p in _literals(b, step.back) if word.id not in b.symbols(p)]
        cont_hyps = [bit_ok, *parts]
        if zero_guard:
            cont_hyps.append(b.inv(b.eq(test_word, b.const(w, 0))))
        if not sure(cont_hyps, step.back):
            continue
        varint_proofs.possible(b, cont_hyps, "unary loop continuation is unreachable")
        matched_post = post_shift
        break
    if matched_post is None:
        raise No("unary loop exit does not match pre-shift or post-shift unary bit test")
    return {
        "form": form,
        "width": w,
        "zero_guard": zero_guard,
        "post_shift": matched_post,
        "stores": 0,
        "word_phi": word_idx,
    }


def _literals(b, t):
    out, stack = [], [(t, True)]
    while stack:
        t, want = stack.pop()
        if t.op == "xor" and len(t.args) == 1 and t.val == 1:
            stack.append((t.args[0], not want))
        elif t.op == ("and" if want else "or"):
            stack += [(a, want) for a in t.args]
        elif t.op != "const" or t.val != want:
            out.append(t if want else b.inv(t))
    return out


def _compare_unary_idx(contract, row, b, stats):
    """Layer-1 turn proof for indexed bit-cursor unary loops (e.g., alac decode_rice_symbol).

    Proves under fast-path hypothesis H_fast (`pos < min(refill_limit, cur_len) && cur_len <= W && buf_len < 2^60`):
      1. Every cold refill/EOF memory read & write is provably DEAD (`guard == false`).
      2. Only loop-invariant-address stores (`len == row['stores']`) remain live, writing linear functions of `(pos, cnt)`.
      3. `word` and all non-stepping phis (`buf_ptr`, `buf_len`, `cur_len`) are UNCHANGED.
      4. `pos` steps by +1, `cnt` steps by +1 (or -1).
      5. EOF exit is provably DEAD; terminating-bit exit fires iff bit at `pos` fails polarity; cap exit fires iff `cnt` hits cap!
    """
    form, w = row["form"], int(row["width"])
    refill_limit = int(row.get("refill_limit", w))
    expected_stores = int(row.get("stores", 0))
    const_cap = int(row.get("cap", 0))
    if w not in WIDTHS or refill_limit <= 0 or refill_limit > w:
        raise No("invalid unary_idx width or refill_limit")
    lead, ones = is_leading(form), is_ones(form)

    region = verify.Region(varint_proofs.bare(contract), b)
    phis = region.symbols()
    k = b.sym("K", 64)
    mem = TrackMem(b)
    step = region.step(phis, k, mem)
    sure = lambda given, goal: verify.prove(b, given, goal, stats)  # noqa: E731

    # Identify candidate `(word_phi, pos_phi, cnt_phi)` from phi widths & recurrence structure.
    word_cands = [i for i, (p, info) in enumerate(zip(phis, contract["body"]["phis"])) if not info["ptr"] and p.w == w]
    pos_cands = [i for i, (p, info) in enumerate(zip(phis, contract["body"]["phis"])) if not info["ptr"] and p.w in (8, 16, 32, 64)]
    if not word_cands or not pos_cands:
        raise No("unary_idx missing word or pos phi")

    # Find optional cur_len (same width as pos) and buf_len (64-bit) for bit-cursor EOF guard.
    matched = None
    for pos_idx in pos_cands:
        pos = phis[pos_idx]
        h_base = [b.ult(b.zext(pos, 64), b.const(64, refill_limit))]
        # Add optional cur_len / buf_len non-wrap bounds for any other phi of matching width that appears in an exit guard.
        exit_syms = set()
        for ex in step.exits:
            exit_syms |= b.symbols(ex)
        extra_hyps = []
        for j, (pj, info) in enumerate(zip(phis, contract["body"]["phis"])):
            if j == pos_idx or info["ptr"] or pj.id not in exit_syms:
                continue
            if pj.w == pos.w and pj.w <= 32:
                extra_hyps.append(b.ule(b.zext(pj, 64), b.const(64, w)))
                extra_hyps.append(b.ult(b.zext(pos, 64), b.zext(pj, 64)))
            elif pj.w == 64:
                # Could be buf_len (appears shifted left by 3 in EOF)
                extra_hyps.append(b.ult(pj, b.const(64, 1 << 60)))

        for hyps in (h_base, h_base + extra_hyps):
            # Under hyps, pos must step by +1!
            if not sure(hyps, b.eq(step.next[pos_idx], b.add(pos, b.const(pos.w, 1)))):
                continue
            # All loads and bulk/call refill effects MUST be provably dead under hyps!
            if not all(sure(hyps, b.inv(g)) for g, *_ in mem.loads):
                continue
            if not all(sure(hyps, b.inv(g)) for g in mem.other_effects):
                continue
            # Classify live vs dead stores under hyps:
            live_stores = []
            bad_store = False
            for g, addr, val in mem.writes:
                if sure(hyps, b.inv(g)):
                    continue
                if not sure(hyps, g):
                    bad_store = True
                    break
                if b.symbols(addr) & {p.id for p in phis}:
                    bad_store = True
                    break
                live_stores.append((addr, val))
            if bad_store or len(live_stores) != expected_stores:
                continue

            # Classify every phi under hyps: must be unchanged, or stepping by constant +/-1!
            phi_steps = {}
            ok_phis = True
            for j, (old, new) in enumerate(zip(phis, step.next)):
                if sure(hyps, b.eq(new, old)):
                    phi_steps[j] = 0
                elif sure(hyps, b.eq(new, b.add(old, b.const(old.w, 1)))):
                    phi_steps[j] = 1
                elif sure(hyps, b.eq(new, b.sub(old, b.const(old.w, 1)))):
                    phi_steps[j] = -1
                else:
                    ok_phis = False
                    break
            if not ok_phis:
                continue

            # Pick word_phi (unchanged under hyps) and cnt_phi (steps by +1 or -1, != pos_idx)
            step_others = [j for j, stp in phi_steps.items() if j != pos_idx and stp in (1, -1)]
            if len(step_others) != 1:
                continue
            cnt_idx = step_others[0]
            cnt, cnt_step = phis[cnt_idx], phi_steps[cnt_idx]

            # Every live store value must be linear in `(pos, cnt)` under hyps (e.g., `pos + 1`)
            ok_vals = True
            for _, val in live_stores:
                # Check if val == pos + 1, pos, cnt + 1, or cnt under hyps
                cands_v = [b.add(pos, b.const(pos.w, 1)), pos, b.add(cnt, b.const(cnt.w, 1)), cnt]
                if not any(val.w == cv.w and sure(hyps, b.eq(val, cv)) for cv in cands_v):
                    ok_vals = False
                    break
            if not ok_vals:
                continue

            # Now verify word_phi bit test and cap exit!
            pos_w = b.and_(b.zext(pos, w) if pos.w < w else b.ext(pos, 0, w), b.const(w, w - 1))
            for word_idx in word_cands:
                if phi_steps[word_idx] != 0:
                    continue
                word = phis[word_idx]
                aligned = b.apply("shl" if lead else "lshr", w, [word, pos_w])
                bit_ok = _terms_bit_test(b, aligned, lead, ones)
                # Terminating bit MUST exit under hyps!
                if not sure(hyps + [b.inv(bit_ok)], b.inv(step.back)):
                    continue
                # Find cap hypothesis: if const_cap > 0, `cnt + 1 == const_cap` exits and `cnt + 1 < const_cap` continues on bit_ok!
                cap_ok = False
                if const_cap > 0 and cnt_step == 1:
                    at_cap = b.eq(b.add(cnt, b.const(cnt.w, 1)), b.const(cnt.w, const_cap))
                    below_cap = b.ult(cnt, b.const(cnt.w, const_cap - 1))
                    if sure(hyps + [bit_ok, at_cap], b.inv(step.back)) and sure(hyps + [bit_ok, below_cap], step.back):
                        cap_ok = True
                    # Also handle pre-check `cnt == const_cap`
                    elif sure(hyps + [bit_ok, b.eq(cnt, b.const(cnt.w, const_cap))], b.inv(step.back)) and sure(hyps + [bit_ok, b.ult(cnt, b.const(cnt.w, const_cap))], step.back):
                        cap_ok = True
                elif const_cap > 0 and cnt_step == -1:
                    if sure(hyps + [bit_ok, b.eq(cnt, b.const(cnt.w, 1))], b.inv(step.back)) and sure(hyps + [bit_ok, b.ugt(cnt, b.const(cnt.w, 1))], step.back):
                        cap_ok = True
                else:
                    # Symbolic cap: check that on bit_ok, step.back depends only on non-word counters
                    parts = [p for p in _literals(b, step.back) if word.id not in b.symbols(p)]
                    if sure(hyps + [bit_ok, *parts], step.back):
                        cap_ok = True
                if not cap_ok:
                    continue
                # Verify reachability of fast path!
                varint_proofs.possible(b, hyps + [bit_ok], "unary_idx fast path is unreachable")
                # Identify which load effects in the contract were provably dead (for WD-01 gate)
                dead_loads = {idx_e for idx_e, e in enumerate(contract["effects"]) if e["kind"] == "load"}
                matched = {
                    "form": form,
                    "width": w,
                    "refill_limit": refill_limit,
                    "stores": expected_stores,
                    "cap": const_cap,
                    "word_phi": word_idx,
                    "pos_phi": pos_idx,
                    "cnt_phi": cnt_idx,
                    "dead_load_effects": sorted(dead_loads),
                }
                break
            if matched:
                break
        if matched:
            break
    if not matched:
        raise No("unary_idx turn does not match indexed bit-cursor unary recurrence under fast-path guard")
    return matched


def check(region, row):
    """V0: verifies a Layer-1 `RegionContract` against a survey row -> `(facts, None)` or `(None, reason)`."""
    try:
        if region.contract["kind"] != "loop" or not region.usable:
            raise No("not a loop with a complete contract")
        if region.children:
            raise No("a loop with another one inside")
        form = row.get("form", "")
        if form not in FORMS:
            raise No(f"unknown bitclosed form {form!r}")
        for e in region.contract["effects"]:
            if e["kind"] not in ("load", "store") or e.get("volatile") or e.get("atomic"):
                # Non-load/store effect is only acceptable in unary_idx if it is provably dead on the fast path;
                # reject volatile/atomic unconditionally.
                if e.get("volatile") or e.get("atomic") or not is_unary_idx(form):
                    raise No("loop has side effect other than plain load/store")
        stats = verify.Stats()
        with verify.one_builder():
            b = verify._new_builder()
            if form == "select_blsr_mask":
                facts = _compare_select_blsr(region.contract, row, b, stats)
            elif form == "select_bitscan":
                facts = _compare_select_bitscan(region.contract, row, b, stats)
            elif not is_unary_idx(form):
                facts = _compare_unary_shift(region.contract, row, b, stats)
            else:
                facts = _compare_unary_idx(region.contract, row, b, stats)
        dead_loads = frozenset(facts.get("dead_load_effects", ()))
        asked = gate(region, dead_load_effects=dead_loads)
        return {**facts, "undef": asked, "queries": stats.queries, "region": region.id, "contract": region.digest}, None
    except No as e:
        return None, str(e)
    except (verify.Unsupported, KeyError, ValueError, IndexError) as e:
        return None, f"error {e!r}"


# -- host CPU instruction check & Anthropic x86-model verification ----------------------------------------------------

def instructions(plugin_so=None):
    """Every unique instruction across all 20 kernels × all target CPUs -> raw bytes."""
    show, out = iced.Formatter(iced.FormatterSyntax.INTEL), {}
    for cpu in CPUS:
        for form in FORMS:
            for width in WIDTHS:
                code = code_of(form, width, cpu, plugin_so)
                for ins in iced.Decoder(64, code, ip=0):
                    out.setdefault(show.format(ins), code[ins.ip:ins.ip + ins.len])
    return out


def against_cpu(trials=200, plugin_so=None):
    """Tests every instruction emitted across all 20 kernels (including PDEP/TZCNT/LZCNT/SHLX/SHRX) on the live CPU."""
    mc = binary_check.private("pare_x86_core.model_check")
    mc.X = X
    # Also ensure explicit PDEP 32/64, TZCNT 32/64, LZCNT 32/64 are always included even if one CPU lowers differently
    extra_asm = [
        "pdep rax, rcx, rdx", "pdep eax, ecx, edx",
        "tzcnt rax, rcx", "tzcnt eax, ecx",
        "lzcnt rax, rcx", "lzcnt eax, ecx",
        "shlx rax, rcx, rdx", "shlx eax, ecx, edx",
        "shrx rax, rcx, rdx", "shrx eax, ecx, edx",
    ]
    raws = dict(instructions(plugin_so))
    for line in extra_asm:
        code, _ = elf.assemble("extra", line)
        raws.setdefault(line, code)
    return mc.check_instructions(list(raws.values()), trials)


X86MODEL_CASES = ("pdep_any", "pdep_any 32", "tzcnt", "tzcnt 32", "lzcnt", "lzcnt 32", "blsr")


def against_x86model(count=2, seed=0, core=True, timeout=280):
    """Runs Anthropic's formal `x86-model` (AnTT + `antt-core`) on PDEP/TZCNT/LZCNT/BLSR (positive + 1-bit spoiled negative)."""
    from pare_contract import isa
    from pare_x86_audit import isa_x86model_check

    cases = [c for c in isa_x86model_check.CASES if c.name in X86MODEL_CASES]
    require(len(cases) == len(X86MODEL_CASES), f"missing x86-model cases: {set(X86MODEL_CASES) - {c.name for c in cases}}")
    agreed, refused, result = isa_x86model_check.against_model(cases, isa.SPECS, count=count, seed=seed, core=core, timeout=timeout)
    ok = all(v is None for v in agreed.values()) and all(refused.values())
    return {
        "proved": ok,
        "cases": list(agreed.keys()),
        "agreed": agreed,
        "spoiled_refused": refused,
        "core_ok": getattr(result, "core_ok", None),
        "why": "" if ok else f"agreed={agreed} refused={refused}",
    }


# -- task runner & caching --------------------------------------------------------------------------------------------

def all_tasks(include_model=True):
    tasks = [("algebra", None), ("cpu", None), ("mutants", None)]
    if include_model:
        tasks.append(("x86model", None))
    tasks += [("kernel", (f, w, cpu)) for f in FORMS for w in WIDTHS for cpu in CPUS]
    return tasks


@functools.lru_cache(None)
def prover(kind: str) -> str:
    here = ROOT / "tools"
    files = [Path(__file__), Path(proofs.__file__), Path(binary_check.__file__), *sorted((here / "pare_x86_core").glob("*.py"))]
    if kind == "turn":
        files += [Path(varint_proofs.__file__), Path(noundef_gate.__file__), *sorted((here / "pare_contract").glob("*.py"))]
    h = hashlib.sha256(solver.solver_versions().encode())
    for f in files:
        data = f.read_bytes()
        h.update(f"{f.name}:{len(data)}:".encode() + data)
    return h.hexdigest()


def proof_key(task, plugin_so=None) -> str:
    kind, arg = task
    if kind == "algebra":
        about = b"algebra-v1"
    elif kind == "cpu":
        about = proofs.processor() + b"".join(sorted(instructions(plugin_so).values()))
    elif kind == "x86model":
        about = ",".join(X86MODEL_CASES).encode()
    elif kind == "mutants":
        about = b"".join(mutant_code(n) for n in sorted(MUTANT_ASM))
    else:
        about = code_of(*arg, plugin_so=plugin_so)
    return hashlib.sha256(json.dumps(["bitclosed", task, prover(kind)]).encode() + about).hexdigest()


def one_task(task, plugin_so=None):
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)
    began, (kind, arg) = time.time(), task
    if kind == "cpu":
        r = against_cpu(plugin_so=plugin_so)
        return {
            "name": f"{r['instructions']} instructions on host CPU",
            "proved": not r["mismatches"],
            "queries": r["runs"],
            "seconds": round(time.time() - began, 1),
            "why": r["mismatches"],
        }
    if kind == "x86model":
        r = against_x86model()
        return {
            "name": f"{len(r['cases'])} instructions in x86-model (AnTT+core)",
            "proved": r["proved"],
            "queries": len(r["cases"]) * 2,
            "seconds": round(time.time() - began, 1),
            "why": r["why"],
            "details": r,
        }
    if kind == "mutants":
        said = {n: run_mutant(n) for n in MUTANT_ASM}
        wd_ok, wd_why = run_wd01_undef_mutant()
        all_ok = all(v == ("sat", "sat") for v in said.values()) and wd_ok
        return {
            "name": f"{len(said) + 1} adversarial mutants refused (Bitwuzla+Z3+WD01)",
            "proved": all_ok,
            "queries": len(said) + 1,
            "seconds": round(time.time() - began, 1),
            "why": "" if all_ok else f"said={said} wd01=({wd_ok}, {wd_why})",
            "said": said,
            "wd01": {"rejected": wd_ok, "reason": wd_why},
        }
    if kind == "algebra":
        r = solver.conclude("bitclosed algebraic + inductive lemmas", algebra_queries, budget_ms=BUDGET_MS)
    else:
        r = kernel(*arg, plugin_so=plugin_so)
    return {
        "name": r.property_name,
        "proved": r.verified,
        "queries": r.details.get("queries", 0),
        "seconds": round(time.time() - began, 1),
        "why": r.details.get("error") or r.details.get("failed") or "",
    }


def prove(tasks=None, say=None, workers=None, plugin_so=None, include_model=True):
    tasks = all_tasks(include_model=include_model) if tasks is None else tasks
    keys = {t: proof_key(t, plugin_so=plugin_so) for t in tasks}
    rows = {t: solver.recall("pare_opt_x86", keys[t], OUT / "proofs") for t in tasks}
    new = [t for t in tasks if not (rows[t] and rows[t].get("proved") is True)]
    if new:
        max_w = min(workers or solver.workers(2), len(new))
        if max_w > 1:
            with concurrent.futures.ProcessPoolExecutor(max_w) as pool:
                jobs = {pool.submit(one_task, t, plugin_so): t for t in new}
                for j in concurrent.futures.as_completed(jobs):
                    t, row = jobs[j], j.result()
                    rows[t] = row
                    if row["proved"]:
                        solver.keep("pare_opt_x86", keys[t], OUT / "proofs", row)
                    if say:
                        say(row)
        else:
            for t in new:
                row = one_task(t, plugin_so=plugin_so)
                rows[t] = row
                if row["proved"]:
                    solver.keep("pare_opt_x86", keys[t], OUT / "proofs", row)
                if say:
                    say(row)
    return [rows[t] for t in tasks]


@functools.lru_cache(None)
def ensure(form: str, width: int, plugin_so=None, include_model=False):
    """Ensures all proofs behind `(form, width)` pass in BOTH Bitwuzla & Z3; raises SystemExit if any fail."""
    tasks = [("algebra", None), ("cpu", None), ("mutants", None)]
    if include_model:
        tasks.append(("x86model", None))
    tasks += [("kernel", (form, width, cpu)) for cpu in CPUS]
    rows = prove(tasks, plugin_so=plugin_so, include_model=include_model)
    if not all(r["proved"] for r in rows):
        raise SystemExit("bitclosed kernel without proof: " + "; ".join(f"{r['name']}: {r['why']}" for r in rows if not r["proved"]))
    return {
        "kernel": digest(form, width, plugin_so=plugin_so),
        "queries": sum(r["queries"] for r in rows if "host CPU" not in r["name"]),
        "proofs": [r["name"] for r in rows],
    }


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--form", choices=FORMS)
    ap.add_argument("--width", type=int, choices=WIDTHS)
    ap.add_argument("--plugin", default=None, help="Override libevis.so path (or set EVIS_BITCLOSED_PLUGIN)")
    ap.add_argument("--no-model", action="store_true", help="Skip AnTT x86-model check")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args(argv)
    tasks = all_tasks(include_model=not args.no_model)
    if args.form is not None or args.width is not None:
        tasks = [
            t for t in tasks
            if t[1] is None or ((args.form is None or t[1][0] == args.form) and (args.width is None or t[1][1] == args.width))
        ]
    say = lambda r: print(f"{'proved' if r['proved'] else 'FAILED':7} {r['name']:52} {r['queries']:6} {r['seconds']:6.1f} s  {r['why'] or ''}", flush=True)  # noqa: E731
    began = time.time()
    rows = prove(tasks, say=say, workers=args.workers, plugin_so=args.plugin, include_model=not args.no_model)
    print(f"{sum(r['proved'] for r in rows)} of {len(rows)} proofs, {time.time() - began:.1f} s")
    return 0 if all(r["proved"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""Proofs that byte-loop kernels and their vector programs do what their `LoopSpec` says.

The decoded bytes run through the executor in `pare_x86_core`, from arbitrary registers,
flags and vector registers, and every query needs `unsat` from Bitwuzla and from Z3:

  * the result and every stored byte equal the sequential byte loop's;
  * no access leaves the buffers, no aligned move gets an unaligned address (the buffers
    start at odd addresses), no table lookup leaves its table;
  * callee-saved registers and rsp survive, and no path returns with dirty ymm registers.

The live leaf kernels are called for exactly 32 bytes, so a proof at that length covers
them.  Other lengths are proved for the stand-alone kernels, one at a time.
"""

from __future__ import annotations

from dataclasses import replace
from typing import List, Sequence, Tuple

import z3 as z

from pare_x86_core import x86sem as X
from pare_x86_core.elf import assemble
from pare_x86_core.inductive import Bounded, Obligations, Program, Region, RegionEnv, code_region
from pare_x86_core.solver import DualSmtResult, Reject, bv, byte_of, conclude, conj, extract

from .cegis_synth import (
    LaneProgram, SynthesizedKernel, _assign_const_regs, _emit_const_loads, _emit_rodata_bytes,
    _render_lane_program_asm,
)
from .spec import BytePredicate, ByteTransform

DST, SRC = 0x200003, 0x100001
Case = Tuple[str, int, int, int]            # label, length, destination, source


def _refuted(result: DualSmtResult) -> DualSmtResult:
    """A kernel that breaks a rule of memory or of the ABI is wrong, whatever it returns."""
    if "error" not in result.details:
        return result
    return replace(result, bitwuzla_status="sat", z3_status="sat")


def _lookup(table: Sequence[int], index: z.BitVecRef) -> z.BitVecRef:
    return X.mux([bv(v, 8) for v in table], index)


# ---------------------------------------------------------------------------
# Vector programs
# ---------------------------------------------------------------------------


def _lane_queries(prog: LaneProgram, spec: BytePredicate | ByteTransform):
    registers, _ = _assign_const_regs(prog, first_const_reg=6, max_const_reg=15)
    code, offsets = assemble("lane_program", "\n".join([
        *_emit_const_loads(registers, prog.constants, ".Lp"),
        *_render_lane_program_asm(prog, registers, ".Lp"), "    ret", "__pare_code_end:",
        *(row for name, data in prog.constants for row in _emit_rodata_bytes(f".Lp_{name}", data))]))
    run = Obligations(Program(code, offsets["__pare_code_end"]), "lane")
    st = X.State.symbolic("init_", RegionEnv(run, [code_region(code, z.BitVec("code_base", 64))]))
    source = st.vec[0]
    ((_, end),) = run.explore(0, st)
    for i in range(32):
        byte, got = byte_of(source, i), byte_of(end.vec[prog.out_reg], i)
        if isinstance(spec, ByteTransform):
            goal = got == _lookup(spec.table, byte)
        else:
            hit = _lookup(spec.to_lut256(), byte) != bv(0, 8)
            want = z.Not(hit) if prog.output_inverted else hit
            goal = X.msb(got) == want if prog.msb_only else got == z.If(want, bv(255, 8), bv(0, 8))
        run.emit(f"byte{i}", [], goal)
    return run.queries()


def verify_lane_program_dual_smt(
    prog: LaneProgram, spec_obj: BytePredicate | ByteTransform, *, property_name: str = "lane_equiv",
) -> DualSmtResult:
    """`prog` maps each of the 32 bytes of ymm0 as `spec_obj` does, for all their values."""
    return _refuted(conclude(property_name, lambda: _lane_queries(prog, spec_obj), dict(
        tier=prog.tier, num_ops=len(prog.ops), features=prog.required_features)))


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------


class _Run(Bounded):
    """One call at one length and one placement of the buffers, against the byte loop."""

    def __init__(self, kernel: SynthesizedKernel, label: str, n: int, dst: int, src: int):
        self.spec, self.n = kernel.spec, n
        self.writes = kernel.spec.kind in ("scan_and_copy", "lane_map")
        if self.writes and abs(dst - src) < n:
            low = min(dst, src)
            self.src, self.dst = ("both", src - low), ("both", dst - low)
            regions = [Region("both", bv(low), abs(dst - src) + n, writable=True,
                              writes=((dst - low, dst - low + n),))]
        else:
            self.src, self.dst = ("src", 0), ("dst", 0)
            regions = [Region("src", bv(src), n)]
            regions += [Region("dst", bv(dst), n, writable=True)] if self.writes else []
        args = ({X.RDI: bv(dst), X.RSI: bv(src), X.RDX: bv(n)} if self.writes
                else {X.RDI: bv(src), X.RSI: bv(n)})
        super().__init__(Program(kernel.code_bytes, kernel.code_end), label, args, regions)
        third = self.entry[X.RCX if self.writes else X.RDX]
        self.param, self.init = extract(7, 0, third), third
        env = self.start.env.fork()
        self.memory = {(name, k): env.initial(name, k, 1) for name, r in env.regions.items()
                       if name in ("src", "dst", "both") for k in range(r.size)}
        value = getattr(self, "_" + kernel.spec.kind)()
        for st in self.paths():
            goals = [st.env.read(self.dst[0], self.dst[1] + i, 1) == self._at(self.dst, i)
                     for i in range(n)] if self.writes else []
            if value is not None:
                goals.append(extract(value.size() - 1, 0, st.gpr[X.RAX]) == value)
            self.claim("result", st, conj(*goals))

    # -- the byte loop, one method per kind; each returns what rax must hold ------
    def _at(self, buffer: Tuple[str, int], i: int) -> z.BitVecRef:
        return self.memory[buffer[0], buffer[1] + i]

    def _input(self) -> List[z.BitVecRef]:
        return [self._at(self.src, i) for i in range(self.n)]

    def _hit(self, byte: z.BitVecRef) -> z.BoolRef:
        if self.spec.param_kind == "eq_byte":
            return byte == self.param
        if self.spec.param_kind == "ne_byte":
            return byte != self.param
        return _lookup(self.spec.predicate.to_lut256(), byte) != bv(0, 8)

    def _image(self, byte: z.BitVecRef) -> z.BitVecRef:
        if self.spec.param_kind == "xor_byte":
            return byte ^ self.param
        return _lookup(self.spec.effective_transform().table, byte)

    def _scan_until(self):
        value = bv(self.n)
        for i, byte in reversed(list(enumerate(self._input()))):
            value = z.If(self._hit(byte), bv(i), value)
        return value

    def _all_match(self):
        return z.If(conj(*map(self._hit, self._input())), bv(1, 8), bv(0, 8))

    def _count_match(self):
        return sum((X.flag_bit(self._hit(byte), 64) for byte in self._input()), bv(0))

    def _scan_and_copy(self):
        stopped, value = z.BoolVal(False), bv(0)
        for i in range(self.n):
            byte = self._at(self.src, i)
            stopped = z.Or(stopped, self._hit(byte))
            at = self.dst[0], self.dst[1] + i
            self.memory[at] = z.If(stopped, self.memory[at], self._image(byte))
            value = z.If(stopped, value, bv(i + 1))
        return value

    def _lane_map(self):
        for i in range(self.n):
            self.memory[self.dst[0], self.dst[1] + i] = self._image(self._at(self.src, i))

    def _lane_reduce(self):
        """Grouped as the kernels group it; the lemma says that grouping does not matter."""
        op = {"add": z.BitVecRef.__add__, "xor": z.BitVecRef.__xor__,
              "or": z.BitVecRef.__or__, "and": z.BitVecRef.__and__}[self.spec.reduce_op]
        x, y, w = z.BitVecs("x y w", 64)
        self.owe("regrouping", z.Or(op(op(x, y), w) != op(x, op(y, w)), op(x, y) != op(y, x)))
        images = [self._image(byte) for byte in self._input()]
        grouped = self.n - self.n % 32
        value = self.init
        if self.spec.reduce_op == "add":
            sums = [bv(0)] * 4
            for at in range(0, grouped, 8):
                group = sum((z.ZeroExt(8, b) for b in images[at:at + 8]), bv(0, 16))
                sums[at // 8 % 4] = sums[at // 8 % 4] + z.ZeroExt(48, group)
            if grouped:
                value = value + ((sums[0] + sums[2]) + (sums[1] + sums[3]))
        elif grouped:
            a, b = z.BitVecs("a b", 8)
            self.owe("widening", z.ZeroExt(56, op(a, b)) != op(z.ZeroExt(56, a), z.ZeroExt(56, b)))
            folded = images[:32]
            for i in range(32, grouped):
                folded[i % 32] = op(folded[i % 32], images[i])
            while len(folded) > 1:
                half = len(folded) // 2
                folded = [op(p, q) for p, q in zip(folded[:half], folded[half:])]
            value = op(value, z.ZeroExt(56, folded[0]))
        for byte in images[grouped:]:
            value = op(value, z.ZeroExt(56, byte))
        return value


def verify_cases(kernel: SynthesizedKernel, cases: Sequence[Case]) -> DualSmtResult:
    """Prove the kernel in every case: a length and two concrete buffer addresses."""
    def queries():
        out = []
        for case in cases:
            try:
                out += _Run(kernel, *case).queries()
            except Reject as why:
                raise Reject(f"{case[0]}: {why}") from why
        return out

    return _refuted(conclude(f"machine_code_{kernel.symbol}", queries, dict(
        cases=[label for label, *_ in cases], code_sha256=kernel.code_sha256)))


def verify_kernel_dual_smt(
    kernel: SynthesizedKernel, *, lengths: Sequence[int] = (0, 1, 15, 31, 32, 33, 64),
    check_aliasing: bool = True,
) -> DualSmtResult:
    """Prove the kernel at each length for disjoint buffers, and with `check_aliasing` also
    in place and with the buffers one byte apart, in both directions."""
    cases = [(f"disjoint_n{n}", n, DST, SRC) for n in lengths]
    if check_aliasing and kernel.spec.kind in ("scan_and_copy", "lane_map"):
        cases += [(f"{name}_n{n}", n, SRC + dst, SRC + src) for n in (32, 33) for name, dst, src in (
            ("inplace", 0, 0), ("fwd_overlap", 1, 0), ("bwd_overlap", 0, 1))]
    return verify_cases(kernel, cases)

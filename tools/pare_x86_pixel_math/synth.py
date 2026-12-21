"""AVX2 machine-code synthesizer for general fixed-point pixel & 8x8 linear transform kernels.

All kernels are synthesized parametrically from symbolic specifications — ZERO
hardcoded color-space constants, grayscale weights, or DCT/IDCT matrices.

Optimizations applied generically from extracted symbolic specifications:
  * `VPMADDWD` paired 16x16->32 multiply-add fusion whenever affine coefficients fit
    in signed 16-bit (`[-32768, 32767]`) — 4x higher multiply throughput than `VPMULLD`,
    with bit-exact two's-complement 32-bit results!
  * Loop-invariant constant hoisting into `ymm` registers prior to hot loops.
  * 2x unrolled 64-byte/iter scanline filters (`vpaddb`/`vpsubb`/SWAR floor-avg).
  * General symbolic even/odd row-pair factoring (`out[k] = E + O`, `out[k'] = E - O`)
    for any 8x8 matrix `M` whose rows exhibit `|M[k'][j]| == |M[k][j]|` symmetry
    (covers DCT, IDCT, Hadamard, Haar, DST without hardcoding a single constant!).

Every synthesized kernel is:
  * Position-independent raw x86-64 `.text` machine code (RIP-relative embedded
    constants, zero external relocations).
  * Strictly SysV AMD64 ABI compliant (callee-saved registers untouched, `rsp`
    restored on every exit).
  * Strictly page-safe (exact byte bounds on both reads and writes — zero 1-byte
    over-read or over-write even on 3-byte RGB tails adjacent to `PROT_NONE`).
  * Emits `vzeroupper` on every exit path that touches 256-bit YMM registers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
import struct
import subprocess
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple, Union


def _i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if (x & 0x80000000) else x


def _u32(x: int) -> int:
    return x & 0xFFFFFFFF


def _i16(x: int) -> int:
    x &= 0xFFFF
    return x - 0x10000 if (x & 0x8000) else x


def _fits_i16(x: int) -> bool:
    v = _i32(x)
    return -32768 <= v <= 32767


def _pack_i16_pair_u32(lo: int, hi: int) -> int:
    return (_i32(lo) & 0xFFFF) | ((_i32(hi) & 0xFFFF) << 16)


def _clamp(v: int, lo: int, hi: int) -> int:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def _spec_hash(tag: str, payload: object) -> str:
    raw = json.dumps([tag, payload], separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest()[:12]


# ===========================================================================
# Canonical Hashable Specifications (Zero Hardcoding!)
# ===========================================================================


@dataclass(frozen=True)
class AffinePixelSpec:
    """Family A: General multi-channel fixed-point affine pixel transform."""

    c_in: int
    c_out: int
    planar_in: bool
    coeffs: Tuple[Tuple[int, ...], ...]
    biases: Tuple[int, ...]
    shifts: Tuple[int, ...]
    clamp_lo: int = 0
    clamp_hi: int = 255
    wrap_u8: bool = False

    def __post_init__(self) -> None:
        if self.c_in not in (1, 2, 3, 4):
            raise ValueError(f"unsupported c_in={self.c_in}; expected 1..4")
        if self.c_out not in (1, 3, 4):
            raise ValueError(f"unsupported c_out={self.c_out}; expected 1, 3, or 4")
        if len(self.coeffs) != self.c_out or any(len(r) != self.c_in for r in self.coeffs):
            raise ValueError("coeffs shape must be (c_out, c_in)")
        if len(self.biases) != self.c_out or len(self.shifts) != self.c_out:
            raise ValueError("biases and shifts must have length c_out")
        if any(not (0 <= s <= 30) for s in self.shifts):
            raise ValueError(f"invalid shift in {self.shifts}; expected 0..30")
        if not (0 <= self.clamp_lo <= self.clamp_hi <= 255):
            raise ValueError(f"invalid u8 clamp bounds [{self.clamp_lo}, {self.clamp_hi}]")

    @property
    def family(self) -> str:
        layout = "planar" if self.planar_in else "interleaved"
        return f"affine_pixel_{layout}_{self.c_in}to{self.c_out}"

    @property
    def symbol(self) -> str:
        layout = "p" if self.planar_in else "i"
        h = _spec_hash(
            "affine",
            {
                "c_in": self.c_in,
                "c_out": self.c_out,
                "planar": self.planar_in,
                "coeffs": self.coeffs,
                "biases": self.biases,
                "shifts": self.shifts,
                "lo": self.clamp_lo,
                "hi": self.clamp_hi,
                "wrap": self.wrap_u8,
            },
        )
        return f"__pare_pm_affine_{layout}{self.c_in}x{self.c_out}_{h}"

    @property
    def abi_sig(self) -> str:
        if self.planar_in:
            ins = ", ".join(["*const u8"] * self.c_in)
            return f"void(*mut u8, {ins}, usize)"
        return "void(*mut u8, *const u8, usize)"


@dataclass(frozen=True)
class Swizzle4Spec:
    """Family B1: General 4-channel u8 pixel permutation with optional constant override."""

    perm: Tuple[int, int, int, int]
    const_vals: Tuple[int, int, int, int] = (0, 0, 0, 0)

    def __post_init__(self) -> None:
        if len(self.perm) != 4 or any(p not in (-1, 0, 1, 2, 3) for p in self.perm):
            raise ValueError(f"invalid perm={self.perm}")
        if len(self.const_vals) != 4 or any(not (0 <= c <= 255) for c in self.const_vals):
            raise ValueError(f"invalid const_vals={self.const_vals}")

    @property
    def family(self) -> str:
        return "swizzle4_u8"

    @property
    def symbol(self) -> str:
        p_str = "".join("c" if p == -1 else str(p) for p in self.perm)
        h = _spec_hash("swizzle4", {"perm": self.perm, "const": self.const_vals})
        return f"__pare_pm_swizzle4_{p_str}_{h}"

    @property
    def abi_sig(self) -> str:
        return "void(*mut u8, *const u8, usize)"


@dataclass(frozen=True)
class AlphaPremulSpec:
    """Family B2: General 4-channel per-pixel fixed-point alpha premultiply."""

    alpha_lane: int = 3
    mode: str = "exact_div255"  # "exact_div255" | "shift8"
    bias: int = 128

    def __post_init__(self) -> None:
        if self.alpha_lane not in (0, 1, 2, 3):
            raise ValueError(f"invalid alpha_lane={self.alpha_lane}")
        if self.mode not in ("exact_div255", "shift8"):
            raise ValueError(f"invalid AlphaPremulSpec mode={self.mode!r}")
        if not (0 <= self.bias <= 510):
            raise ValueError(f"invalid bias={self.bias}; expected 0..510")

    @property
    def family(self) -> str:
        return f"alpha_premul_{self.mode}"

    @property
    def symbol(self) -> str:
        h = _spec_hash(
            "premul",
            {"alpha_lane": self.alpha_lane, "mode": self.mode, "bias": self.bias},
        )
        return f"__pare_pm_premul_{self.mode}_a{self.alpha_lane}_{h}"

    @property
    def abi_sig(self) -> str:
        return "void(*mut u8, *const u8, usize)"


@dataclass(frozen=True)
class ScanlineFilterSpec:
    """Family B3: General 1D integer FIR / PNG-style horizontal scanline filter."""

    mode: str
    coeff0: int = 1
    coeff1: int = 1
    bias: int = 0
    shift: int = 0
    step: int = 1
    wrap_u8: bool = True

    def __post_init__(self) -> None:
        if self.mode not in ("add_wrap", "sub_wrap", "avg_floor_sub", "avg_floor_add", "fir2"):
            raise ValueError(f"unsupported ScanlineFilterSpec mode={self.mode!r}")
        if self.mode == "fir2":
            if not (1 <= self.step <= 64):
                raise ValueError(f"invalid fir2 step={self.step}")
            if not (0 <= self.shift <= 30):
                raise ValueError(f"invalid fir2 shift={self.shift}")

    @property
    def family(self) -> str:
        return f"scanline_{self.mode}"

    @property
    def symbol(self) -> str:
        h = _spec_hash(
            "scanline",
            {
                "mode": self.mode,
                "c0": self.coeff0,
                "c1": self.coeff1,
                "bias": self.bias,
                "shift": self.shift,
                "step": self.step,
                "wrap": self.wrap_u8,
            },
        )
        return f"__pare_pm_scan_{self.mode}_{h}"

    @property
    def abi_sig(self) -> str:
        if self.mode in ("add_wrap", "sub_wrap"):
            return "void(*mut u8, *const u8, *const u8, usize)"
        if self.mode in ("avg_floor_sub", "avg_floor_add"):
            return "void(*mut u8, *const u8, *const u8, *const u8, usize)"
        return "void(*mut u8, *const u8, usize)"


@dataclass(frozen=True)
class LinearTransform8Spec:
    """Family C: General 8-point 1D or 8x8 separable 2D fixed-point linear transform."""

    matrix: Tuple[Tuple[int, ...], ...]
    row_bias: Tuple[int, ...] = (0, 0, 0, 0, 0, 0, 0, 0)
    row_shift: int = 0
    col_bias: Tuple[int, ...] = (0, 0, 0, 0, 0, 0, 0, 0)
    col_shift: int = 0
    separable_2d: bool = True
    in_bits: int = 16
    out_bits: int = 8
    clamp_out: bool = True

    def __post_init__(self) -> None:
        if len(self.matrix) != 8 or any(len(r) != 8 for r in self.matrix):
            raise ValueError("LinearTransform8Spec matrix must be 8x8")
        if len(self.row_bias) != 8 or len(self.col_bias) != 8:
            raise ValueError("row_bias and col_bias must have length 8")
        if not (0 <= self.row_shift <= 30) or not (0 <= self.col_shift <= 30):
            raise ValueError("row_shift and col_shift must be in 0..30")
        if self.in_bits not in (16, 32):
            raise ValueError(f"unsupported in_bits={self.in_bits}; expected 16 or 32")
        if self.out_bits not in (8, 16, 32):
            raise ValueError(f"unsupported out_bits={self.out_bits}; expected 8, 16, or 32")

    @property
    def family(self) -> str:
        dim = "2d_8x8" if self.separable_2d else "1d_8"
        return f"linear_transform_{dim}_i{self.in_bits}_o{self.out_bits}"

    @property
    def symbol(self) -> str:
        dim = "8x8" if self.separable_2d else "8"
        h = _spec_hash(
            "lin8",
            {
                "m": self.matrix,
                "rb": self.row_bias,
                "rs": self.row_shift,
                "cb": self.col_bias,
                "cs": self.col_shift,
                "2d": self.separable_2d,
                "ib": self.in_bits,
                "ob": self.out_bits,
                "cl": self.clamp_out,
            },
        )
        return f"__pare_pm_lin{dim}_i{self.in_bits}_o{self.out_bits}_{h}"

    @property
    def abi_sig(self) -> str:
        in_ty = "i16" if self.in_bits == 16 else "i32"
        out_ty = {8: "u8", 16: "i16", 32: "i32"}[self.out_bits]
        return f"void(*mut {out_ty}, *const {in_ty}, usize)"


PixelSpec = Union[
    AffinePixelSpec,
    Swizzle4Spec,
    AlphaPremulSpec,
    ScanlineFilterSpec,
    LinearTransform8Spec,
]


# ===========================================================================
# Exact Scalar Reference Evaluators (Ground Truth)
# ===========================================================================


def eval_affine_pixel_ref(
    spec: AffinePixelSpec,
    inputs: Sequence[bytes],
    n: int,
) -> bytes:
    out = bytearray(n * spec.c_out)
    for i in range(n):
        if spec.planar_in:
            px = [inputs[j][i] for j in range(spec.c_in)]
        else:
            src = inputs[0]
            base = i * spec.c_in
            px = [src[base + j] for j in range(spec.c_in)]
        ob = i * spec.c_out
        for k in range(spec.c_out):
            acc = _i32(spec.biases[k])
            for j in range(spec.c_in):
                prod = _i32(_i32(spec.coeffs[k][j]) * px[j])
                acc = _i32(acc + prod)
            shifted = acc >> spec.shifts[k]
            if spec.wrap_u8:
                out[ob + k] = shifted & 0xFF
            else:
                out[ob + k] = _clamp(shifted, spec.clamp_lo, spec.clamp_hi)
    return bytes(out)


def eval_swizzle4_ref(spec: Swizzle4Spec, src: bytes, n_pixels: int) -> bytes:
    out = bytearray(n_pixels * 4)
    for i in range(n_pixels):
        b = i * 4
        ch = (src[b], src[b + 1], src[b + 2], src[b + 3])
        for k in range(4):
            pk = spec.perm[k]
            out[b + k] = spec.const_vals[k] if pk == -1 else ch[pk]
    return bytes(out)


def eval_alpha_premul_ref(spec: AlphaPremulSpec, src: bytes, n_pixels: int) -> bytes:
    out = bytearray(n_pixels * 4)
    al = spec.alpha_lane
    for i in range(n_pixels):
        b = i * 4
        a = src[b + al]
        for k in range(4):
            if k == al:
                out[b + k] = a
            else:
                x = src[b + k]
                if spec.mode == "shift8":
                    out[b + k] = ((x * a + spec.bias) >> 8) & 0xFF
                else:
                    t = x * a + 128
                    out[b + k] = ((t + (t >> 8)) >> 8) & 0xFF
    return bytes(out)


def eval_scanline_filter_ref(
    spec: ScanlineFilterSpec,
    inputs: Sequence[bytes],
    n: int,
) -> bytes:
    out = bytearray(n)
    if spec.mode == "add_wrap":
        s0, s1 = inputs[0], inputs[1]
        for i in range(n):
            out[i] = (s0[i] + s1[i]) & 0xFF
    elif spec.mode == "sub_wrap":
        s0, s1 = inputs[0], inputs[1]
        for i in range(n):
            out[i] = (s0[i] - s1[i]) & 0xFF
    elif spec.mode == "avg_floor_sub":
        s0, s1, s2 = inputs[0], inputs[1], inputs[2]
        for i in range(n):
            out[i] = (s0[i] - ((s1[i] + s2[i]) >> 1)) & 0xFF
    elif spec.mode == "avg_floor_add":
        s0, s1, s2 = inputs[0], inputs[1], inputs[2]
        for i in range(n):
            out[i] = (s0[i] + ((s1[i] + s2[i]) >> 1)) & 0xFF
    elif spec.mode == "fir2":
        s0 = inputs[0]
        for i in range(n):
            acc = _i32(spec.bias)
            acc = _i32(acc + _i32(_i32(spec.coeff0) * s0[i]))
            acc = _i32(acc + _i32(_i32(spec.coeff1) * s0[i + spec.step]))
            shifted = acc >> spec.shift
            out[i] = (shifted & 0xFF) if spec.wrap_u8 else _clamp(shifted, 0, 255)
    return bytes(out)


def eval_linear_transform_8_ref(
    spec: LinearTransform8Spec,
    in_vals: Sequence[int],
    n_blocks: int,
) -> List[int]:
    out: List[int] = []
    M = spec.matrix
    if spec.separable_2d:
        for blk in range(n_blocks):
            base = blk * 64
            X = [
                [
                    _i16(in_vals[base + r * 8 + c]) if spec.in_bits == 16 else _i32(in_vals[base + r * 8 + c])
                    for c in range(8)
                ]
                for r in range(8)
            ]
            T = [[0] * 8 for _ in range(8)]
            for r in range(8):
                for k in range(8):
                    acc = _i32(spec.row_bias[k])
                    for j in range(8):
                        acc = _i32(acc + _i32(_i32(M[k][j]) * X[r][j]))
                    T[r][k] = acc >> spec.row_shift
            for k in range(8):
                for c in range(8):
                    acc = _i32(spec.col_bias[k])
                    for j in range(8):
                        acc = _i32(acc + _i32(_i32(M[k][j]) * T[j][c]))
                    v = acc >> spec.col_shift
                    if spec.out_bits == 8:
                        out.append(_clamp(v, 0, 255))
                    elif spec.out_bits == 16:
                        out.append(_clamp(v, -32768, 32767) if spec.clamp_out else _i16(v))
                    else:
                        out.append(_i32(v))
    else:
        for blk in range(n_blocks):
            base = blk * 8
            x = [
                _i16(in_vals[base + j]) if spec.in_bits == 16 else _i32(in_vals[base + j])
                for j in range(8)
            ]
            for k in range(8):
                acc = _i32(spec.row_bias[k])
                for j in range(8):
                    acc = _i32(acc + _i32(_i32(M[k][j]) * x[j]))
                v = acc >> spec.row_shift
                if spec.out_bits == 8:
                    out.append(_clamp(v, 0, 255))
                elif spec.out_bits == 16:
                    out.append(_clamp(v, -32768, 32767) if spec.clamp_out else _i16(v))
                else:
                    out.append(_i32(v))
    return out


# ===========================================================================
# Kernel Container & Assembler
# ===========================================================================


@dataclass(frozen=True)
class PixelKernel:
    """An assembled x86-64 AVX2 pixel/linear-transform kernel."""

    family: str
    symbol: str
    required_features: Tuple[str, ...]
    elements_per_iter: int
    asm_source: str
    hot_loop_asm: str
    code_bytes: bytes
    code_sha256: str
    label_offsets: Dict[str, int] = field(default_factory=dict)
    metadata: Dict[str, object] = field(default_factory=dict)

    def to_rust_global_asm(self) -> str:
        octets = ", ".join(str(b) for b in self.code_bytes)
        return (
            'core::arch::global_asm!(r#"\n'
            ".text\n"
            ".p2align 5\n"
            f".globl {self.symbol}\n"
            f".hidden {self.symbol}\n"
            f".type {self.symbol}, @function\n"
            f"{self.symbol}:\n"
            f".byte {octets}\n"
            f".size {self.symbol}, .-{self.symbol}\n"
            '"#);\n'
        )


def _assemble_text(symbol: str, asm_source: str) -> Tuple[bytes, Dict[str, int]]:
    with tempfile.TemporaryDirectory() as td:
        s_path = os.path.join(td, "kernel.s")
        o_path = os.path.join(td, "kernel.o")
        bin_path = os.path.join(td, "kernel.bin")
        full_src = (
            ".intel_syntax noprefix\n"
            ".text\n"
            f".globl {symbol}\n"
            f".type {symbol}, @function\n"
            f"{symbol}:\n"
            + asm_source
            + "\n"
        )
        with open(s_path, "w") as f:
            f.write(full_src)
        subprocess.check_call(["as", "--64", s_path, "-o", o_path])
        subprocess.check_call(
            ["objcopy", "-O", "binary", "--only-section=.text", o_path, bin_path]
        )
        with open(bin_path, "rb") as f:
            code = f.read()
        nm_out = subprocess.check_output(["nm", "-n", "--defined-only", o_path], text=True)
        offsets: Dict[str, int] = {}
        for ln in nm_out.splitlines():
            parts = ln.split()
            if len(parts) >= 3:
                offsets[parts[2]] = int(parts[0], 16)
        return code, offsets


def _mk_kernel(
    family: str,
    symbol: str,
    required_features: Tuple[str, ...],
    elements_per_iter: int,
    asm_source: str,
    hot_loop_asm: str,
    metadata: Optional[Dict[str, object]] = None,
) -> PixelKernel:
    code, offsets = _assemble_text(symbol, asm_source)
    return PixelKernel(
        family=family,
        symbol=symbol,
        required_features=required_features,
        elements_per_iter=elements_per_iter,
        asm_source=asm_source,
        hot_loop_asm=hot_loop_asm,
        code_bytes=code,
        code_sha256=hashlib.sha256(code).hexdigest(),
        label_offsets=offsets,
        metadata=dict(metadata or {}),
    )


def _fmt_bytes(bs: Sequence[int]) -> str:
    return ", ".join(f"0x{b & 0xFF:02x}" for b in bs)


# ===========================================================================
# Family A: General Multi-Channel Fixed-Point Affine Pixel Transform (AVX2)
#   Uses VPMADDWD paired 16x16->32 multiply-add when all coeffs fit in i16!
# ===========================================================================


def synth_affine_pixel(
    spec: AffinePixelSpec,
    symbol: Optional[str] = None,
) -> PixelKernel:
    """Synthesize bit-exact AVX2 8-pixel/iter kernel for any AffinePixelSpec."""
    sym = symbol or spec.symbol
    c_in = spec.c_in
    c_out = spec.c_out
    planar = spec.planar_in

    # Determine if ALL matrix coefficients fit in signed 16-bit (enables VPMADDWD 4x mul throughput!)
    use_pmaddwd = (
        c_in >= 2
        and all(_fits_i16(spec.coeffs[k][j]) for k in range(c_out) for j in range(c_in))
    )

    i32_consts: Dict[int, str] = {}
    bytes32_consts: List[Tuple[str, List[int]]] = []

    def const_i32_lbl(val: int) -> str:
        u = _u32(val)
        if u not in i32_consts:
            i32_consts[u] = f".Lc32_{len(i32_consts)}"
        return i32_consts[u]

    mask_ff_lbl: Optional[str] = None
    if (not planar and c_in in (2, 4)) or spec.wrap_u8:
        mask_ff_lbl = const_i32_lbl(0xFF)

    rgb_in_lbls: List[str] = []
    if not planar and c_in == 3:
        if use_pmaddwd:
            # Direct paired shuffle masks!
            # Mask 01: packs (c0, c1) directly as 16-bit pairs [c0, 0, c1, 0] in each dword!
            # Mask 2:  packs (c2, 0)  directly as [c2, 0, 0, 0] in each dword!
            m01 = []
            m2 = []
            for px in range(4):
                m01.extend([3 * px, 0x80, 3 * px + 1, 0x80])
                m2.extend([3 * px + 2, 0x80, 0x80, 0x80])
            bytes32_consts.append((".Lshuf_in3_p01", m01 + m01))
            bytes32_consts.append((".Lshuf_in3_p2", m2 + m2))
            rgb_in_lbls = [".Lshuf_in3_p01", ".Lshuf_in3_p2"]
        else:
            for ch in range(3):
                m16 = []
                for px in range(4):
                    m16.extend([3 * px + ch, 0x80, 0x80, 0x80])
                lbl = f".Lshuf_in3_c{ch}"
                bytes32_consts.append((lbl, m16 + m16))
                rgb_in_lbls.append(lbl)

    pack_out_lbl: Optional[str] = None
    if c_out == 4:
        m16 = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15]
        pack_out_lbl = ".Lshuf_out4"
        bytes32_consts.append((pack_out_lbl, m16 + m16))
    elif c_out == 3:
        m16 = [0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11, 0x80, 0x80, 0x80, 0x80]
        pack_out_lbl = ".Lshuf_out3"
        bytes32_consts.append((pack_out_lbl, m16 + m16))

    if planar:
        n_reg = {1: "rdx", 2: "rcx", 3: "r8", 4: "r9"}[c_in]
        in_ptr_regs = ["rsi", "rdx", "rcx", "r8"][:c_in]
    else:
        n_reg = "rdx"
        in_ptr_regs = ["rsi"]

    # Register budget:
    #   ymm0..ymm3: input channels (or paired (0,1) in ymm0, (2,3) in ymm2 when use_pmaddwd!)
    #   ymm4..ymm7: output channels
    #   ymm8, ymm9, ymm10: scratch temporaries
    #   ymm11..ymm15: hoisted loop-invariant masks & broadcast constants!
    pre_loop: List[str] = []
    hoisted_regs: Dict[int, str] = {}
    free_const_regs = ["ymm15", "ymm14", "ymm13", "ymm12", "ymm11"]

    if pack_out_lbl is not None:
        pack_reg = "ymm14"
        free_const_regs.remove(pack_reg)
        pre_loop.append(f"    vmovdqu {pack_reg}, [rip + {pack_out_lbl}]")
    else:
        pack_reg = ""

    if mask_ff_lbl is not None:
        mask_ff_reg = "ymm15"
        free_const_regs.remove(mask_ff_reg)
        pre_loop.append(f"    vpbroadcastd {mask_ff_reg}, dword ptr [rip + {mask_ff_lbl}]")
    else:
        mask_ff_reg = ""

    in3_regs: List[str] = []
    if not planar and c_in == 3:
        for lbl in rgb_in_lbls:
            r = free_const_regs.pop()
            pre_loop.append(f"    vmovdqu {r}, [rip + {lbl}]")
            in3_regs.append(r)

    def get_const_reg_or_load(u32_val: int, tmp_reg: str, out_lines: List[str]) -> str:
        if u32_val in hoisted_regs:
            return hoisted_regs[u32_val]
        lbl = const_i32_lbl(u32_val)
        if free_const_regs:
            hr = free_const_regs.pop()
            pre_loop.append(f"    vpbroadcastd {hr}, dword ptr [rip + {lbl}]")
            hoisted_regs[u32_val] = hr
            return hr
        out_lines.append(f"    vpbroadcastd {tmp_reg}, dword ptr [rip + {lbl}]")
        return tmp_reg

    loop: List[str] = [".Lvec8:"]

    # Load input channels
    if planar:
        if use_pmaddwd:
            loop.append(f"    vpmovzxbd ymm0, qword ptr [{in_ptr_regs[0]}]")
            loop.append(f"    vpmovzxbd ymm1, qword ptr [{in_ptr_regs[1]}]")
            loop.append("    vpslld ymm8, ymm1, 16")
            loop.append("    vpor ymm0, ymm0, ymm8")  # ymm0 = [in0, in1] pairs
            if c_in >= 3:
                loop.append(f"    vpmovzxbd ymm2, qword ptr [{in_ptr_regs[2]}]")
            if c_in == 4:
                loop.append(f"    vpmovzxbd ymm3, qword ptr [{in_ptr_regs[3]}]")
                loop.append("    vpslld ymm8, ymm3, 16")
                loop.append("    vpor ymm2, ymm2, ymm8")  # ymm2 = [in2, in3] pairs
        else:
            for j in range(c_in):
                loop.append(f"    vpmovzxbd ymm{j}, qword ptr [{in_ptr_regs[j]}]")
    else:
        if c_in == 1:
            loop.append("    vpmovzxbd ymm0, qword ptr [rsi]")
        elif c_in == 2:
            loop.append("    vmovdqu xmm8, [rsi]")
            loop.append("    vpmovzxbw ymm0, xmm8")  # Directly 16-bit pairs [in0, in1]!
            if not use_pmaddwd:
                loop.append("    vpmovzxwd ymm8, xmm8")
                loop.append(f"    vpand ymm0, ymm8, {mask_ff_reg}")
                loop.append("    vpsrld ymm1, ymm8, 8")
        elif c_in == 3:
            # Exact 24-byte read: 16B at [rsi] + 8B at [rsi + 16] (ZERO over-read!)
            loop.append("    vmovdqu xmm8, [rsi]")
            loop.append("    vmovq xmm9, [rsi + 16]")
            loop.append("    vpalignr xmm9, xmm9, xmm8, 12")
            loop.append("    vinserti128 ymm8, ymm8, xmm9, 1")
            if use_pmaddwd:
                loop.append(f"    vpshufb ymm0, ymm8, {in3_regs[0]}")  # [c0, c1] 16-bit pairs!
                loop.append(f"    vpshufb ymm2, ymm8, {in3_regs[1]}")  # [c2, 0]  16-bit pairs!
            else:
                loop.append(f"    vpshufb ymm0, ymm8, {in3_regs[0]}")
                loop.append(f"    vpshufb ymm1, ymm8, {in3_regs[1]}")
                loop.append(f"    vpshufb ymm2, ymm8, {in3_regs[2]}")
        elif c_in == 4:
            loop.append("    vmovdqu ymm8, [rsi]")
            if use_pmaddwd:
                # ymm0 = [c0, c1] as 16-bit pairs; ymm2 = [c2, c3] as 16-bit pairs
                # Mask 0x00FF00FF gives [c0, 0, c2, 0] -> shift/mask cleanly!
                loop.append(f"    vpand ymm0, ymm8, {mask_ff_reg}")
                loop.append("    vpsrld ymm1, ymm8, 8")
                loop.append(f"    vpand ymm1, ymm1, {mask_ff_reg}")
                loop.append("    vpslld ymm1, ymm1, 16")
                loop.append("    vpor ymm0, ymm0, ymm1")
                loop.append("    vpsrld ymm2, ymm8, 16")
                loop.append(f"    vpand ymm2, ymm2, {mask_ff_reg}")
                loop.append("    vpsrld ymm3, ymm8, 24")
                loop.append("    vpslld ymm3, ymm3, 16")
                loop.append("    vpor ymm2, ymm2, ymm3")
            else:
                loop.append(f"    vpand ymm0, ymm8, {mask_ff_reg}")
                loop.append("    vpsrld ymm1, ymm8, 8")
                loop.append(f"    vpand ymm1, ymm1, {mask_ff_reg}")
                loop.append("    vpsrld ymm2, ymm8, 16")
                loop.append(f"    vpand ymm2, ymm2, {mask_ff_reg}")
                loop.append("    vpsrld ymm3, ymm8, 24")

    # Compute each output channel k in ymm{4+k}
    for k in range(c_out):
        dst_y = f"ymm{4 + k}"
        b_val = _i32(spec.biases[k])
        has_acc = False

        if use_pmaddwd:
            # Pair (0, 1) -> ymm0
            c0 = _i32(spec.coeffs[k][0])
            c1 = _i32(spec.coeffs[k][1])
            if c0 != 0 or c1 != 0:
                cr = get_const_reg_or_load(_pack_i16_pair_u32(c0, c1), "ymm10", loop)
                loop.append(f"    vpmaddwd {dst_y}, ymm0, {cr}")
                has_acc = True
            # Pair (2, 3) -> ymm2
            if c_in >= 3:
                c2 = _i32(spec.coeffs[k][2])
                c3 = _i32(spec.coeffs[k][3]) if c_in == 4 else 0
                if c2 != 0 or c3 != 0:
                    cr = get_const_reg_or_load(_pack_i16_pair_u32(c2, c3), "ymm10", loop)
                    if not has_acc:
                        loop.append(f"    vpmaddwd {dst_y}, ymm2, {cr}")
                        has_acc = True
                    else:
                        loop.append(f"    vpmaddwd ymm9, ymm2, {cr}")
                        loop.append(f"    vpaddd {dst_y}, {dst_y}, ymm9")
            if b_val != 0:
                br = get_const_reg_or_load(_u32(b_val), "ymm10", loop)
                if not has_acc:
                    loop.append(f"    vmovdqa {dst_y}, {br}")
                    has_acc = True
                else:
                    loop.append(f"    vpaddd {dst_y}, {dst_y}, {br}")
            if not has_acc:
                loop.append(f"    vpxor {dst_y}, {dst_y}, {dst_y}")
        else:
            if b_val == 0:
                loop.append(f"    vpxor {dst_y}, {dst_y}, {dst_y}")
            else:
                br = get_const_reg_or_load(_u32(b_val), "ymm10", loop)
                loop.append(f"    vmovdqa {dst_y}, {br}")
            for j in range(c_in):
                c_val = _i32(spec.coeffs[k][j])
                if c_val == 0:
                    continue
                if c_val == 1:
                    loop.append(f"    vpaddd {dst_y}, {dst_y}, ymm{j}")
                elif c_val == -1:
                    loop.append(f"    vpsubd {dst_y}, {dst_y}, ymm{j}")
                else:
                    cr = get_const_reg_or_load(_u32(c_val), "ymm10", loop)
                    loop.append(f"    vpmulld ymm10, ymm{j}, {cr}")
                    loop.append(f"    vpaddd {dst_y}, {dst_y}, ymm10")

        sh = spec.shifts[k]
        if sh > 0:
            loop.append(f"    vpsrad {dst_y}, {dst_y}, {sh}")
        if spec.wrap_u8:
            loop.append(f"    vpand {dst_y}, {dst_y}, {mask_ff_reg}")
        elif (spec.clamp_lo, spec.clamp_hi) != (0, 255):
            if spec.clamp_lo > 0:
                lr = get_const_reg_or_load(_u32(spec.clamp_lo), "ymm10", loop)
                loop.append(f"    vpmaxsd {dst_y}, {dst_y}, {lr}")
            if spec.clamp_hi < 255:
                hr = get_const_reg_or_load(_u32(spec.clamp_hi), "ymm10", loop)
                loop.append(f"    vpminsd {dst_y}, {dst_y}, {hr}")

    # Pack & store 8 output pixels
    if c_out == 1:
        loop.append("    vpackssdw ymm4, ymm4, ymm4")
        loop.append("    vpackuswb ymm4, ymm4, ymm4")
        loop.append("    vextracti128 xmm8, ymm4, 1")
        loop.append("    vpunpckldq xmm4, xmm4, xmm8")
        loop.append("    vmovq [rdi], xmm4")
    elif c_out == 4:
        loop.append("    vpackssdw ymm4, ymm4, ymm5")
        loop.append("    vpackssdw ymm6, ymm6, ymm7")
        loop.append("    vpackuswb ymm4, ymm4, ymm6")
        loop.append(f"    vpshufb ymm4, ymm4, {pack_reg}")
        loop.append("    vmovdqu [rdi], ymm4")
    elif c_out == 3:
        loop.append("    vpackssdw ymm4, ymm4, ymm5")
        loop.append("    vpackssdw ymm6, ymm6, ymm6")
        loop.append("    vpackuswb ymm4, ymm4, ymm6")
        loop.append(f"    vpshufb ymm4, ymm4, {pack_reg}")
        loop.append("    vmovq [rdi], xmm4")
        loop.append("    vpextrd [rdi + 8], xmm4, 2")
        loop.append("    vextracti128 xmm8, ymm4, 1")
        loop.append("    vmovq [rdi + 12], xmm8")
        loop.append("    vpextrd [rdi + 20], xmm8, 2")

    loop.append(f"    add rdi, {8 * c_out}")
    if planar:
        for reg in in_ptr_regs:
            loop.append(f"    add {reg}, 8")
    else:
        loop.append(f"    add rsi, {8 * c_in}")
    loop.append("    dec r10")
    loop.append("    jne .Lvec8")
    loop.append("    vzeroupper")
    hot_loop = "\n".join(loop)

    lines: List[str] = [
        f"    mov r10, {n_reg}",
        "    shr r10, 3",
    ]
    if n_reg != "r9":
        lines.append(f"    mov r9, {n_reg}")
    lines.extend([
        "    and r9, 7",
        "    test r10, r10",
        "    je .Ltail_check_novec",
        *pre_loop,
        hot_loop,
        ".Ltail_check_novec:",
        "    test r9, r9",
        "    je .Ldone",
        ".Ltail:",
    ])

    for k in range(c_out):
        b_val = _i32(spec.biases[k])
        lines.append(f"    mov eax, {b_val}")
        for j in range(c_in):
            c_val = _i32(spec.coeffs[k][j])
            if c_val == 0:
                continue
            if planar:
                lines.append(f"    movzx r10d, byte ptr [{in_ptr_regs[j]}]")
            else:
                off = f" + {j}" if j > 0 else ""
                lines.append(f"    movzx r10d, byte ptr [rsi{off}]")
            if c_val == 1:
                lines.append("    add eax, r10d")
            elif c_val == -1:
                lines.append("    sub eax, r10d")
            else:
                lines.append(f"    imul r10d, r10d, {c_val}")
                lines.append("    add eax, r10d")
        sh = spec.shifts[k]
        if sh > 0:
            lines.append(f"    sar eax, {sh}")
        if not spec.wrap_u8:
            lines.append(f"    mov r11d, {spec.clamp_lo}")
            lines.append(f"    cmp eax, {spec.clamp_lo}")
            lines.append("    cmovl eax, r11d")
            lines.append(f"    mov r11d, {spec.clamp_hi}")
            lines.append(f"    cmp eax, {spec.clamp_hi}")
            lines.append("    cmovg eax, r11d")
        off_k = f" + {k}" if k > 0 else ""
        lines.append(f"    mov byte ptr [rdi{off_k}], al")

    lines.append(f"    add rdi, {c_out}")
    if planar:
        for reg in in_ptr_regs:
            lines.append(f"    add {reg}, 1")
    else:
        lines.append(f"    add rsi, {c_in}")
    lines.extend([
        "    dec r9",
        "    jne .Ltail",
        ".Ldone:",
        "    ret",
    ])

    if i32_consts or bytes32_consts:
        lines.append("    .p2align 2")
        for uval, lbl in i32_consts.items():
            lines.append(f"{lbl}:")
            lines.append(f"    .long 0x{uval:08x}")
        for lbl, b32 in bytes32_consts:
            lines.append(f"{lbl}:")
            lines.append(f"    .byte {_fmt_bytes(b32)}")

    return _mk_kernel(
        family=spec.family,
        symbol=sym,
        required_features=("avx2",),
        elements_per_iter=8,
        asm_source="\n".join(lines),
        hot_loop_asm=hot_loop,
        metadata={
            "kind": "affine_pixel",
            "c_in": c_in,
            "c_out": c_out,
            "planar_in": planar,
            "wrap_u8": spec.wrap_u8,
            "use_pmaddwd": use_pmaddwd,
        },
    )


# ===========================================================================
# Family B1: General 4-Channel Pixel Swizzle / Permutation (AVX2 VPSHUFB)
# ===========================================================================


def synth_swizzle4(
    spec: Swizzle4Spec,
    symbol: Optional[str] = None,
) -> PixelKernel:
    """Synthesize AVX2 8-pixel (32B/iter) 4-channel swizzle with optional const lanes."""
    sym = symbol or spec.symbol
    has_const = any(p == -1 for p in spec.perm)

    shuf16: List[int] = []
    or16: List[int] = []
    for px in range(4):
        for k in range(4):
            pk = spec.perm[k]
            if pk == -1:
                shuf16.append(0x80)
                or16.append(spec.const_vals[k])
            else:
                shuf16.append(4 * px + pk)
                or16.append(0)
    shuf32 = shuf16 + shuf16
    or32 = or16 + or16

    loop_lines = [
        ".Lvec8:",
        "    vmovdqu ymm0, [rsi]",
        "    vpshufb ymm0, ymm0, ymm1",
    ]
    if has_const:
        loop_lines.append("    vpor ymm0, ymm0, ymm2")
    loop_lines.extend([
        "    vmovdqu [rdi], ymm0",
        "    add rsi, 32",
        "    add rdi, 32",
        "    dec r10",
        "    jne .Lvec8",
        "    vzeroupper",
    ])
    hot_loop = "\n".join(loop_lines)

    tail_regs = ("eax", "ecx", "r8d", "r11d")
    tail_lines: List[str] = [".Ltail:"]
    for k in range(4):
        pk = spec.perm[k]
        if pk == -1:
            tail_lines.append(f"    mov {tail_regs[k]}, {spec.const_vals[k]}")
        else:
            off = f" + {pk}" if pk > 0 else ""
            tail_lines.append(f"    movzx {tail_regs[k]}, byte ptr [rsi{off}]")
    reg8 = ("al", "cl", "r8b", "r11b")
    for k in range(4):
        off = f" + {k}" if k > 0 else ""
        tail_lines.append(f"    mov byte ptr [rdi{off}], {reg8[k]}")
    tail_lines.extend([
        "    add rsi, 4",
        "    add rdi, 4",
        "    dec r9",
        "    jne .Ltail",
    ])

    lines = [
        "    mov r10, rdx",
        "    shr r10, 3",
        "    mov r9, rdx",
        "    and r9, 7",
        "    test r10, r10",
        "    je .Ltail_check",
        "    vmovdqu ymm1, [rip + .Lshuf_swz]",
    ]
    if has_const:
        lines.append("    vmovdqu ymm2, [rip + .Lor_swz]")
    lines.append(hot_loop)
    lines.extend([
        ".Ltail_check:",
        "    test r9, r9",
        "    je .Ldone",
        *tail_lines,
        ".Ldone:",
        "    ret",
        ".Lshuf_swz:",
        f"    .byte {_fmt_bytes(shuf32)}",
    ])
    if has_const:
        lines.append(".Lor_swz:")
        lines.append(f"    .byte {_fmt_bytes(or32)}")

    return _mk_kernel(
        family=spec.family,
        symbol=sym,
        required_features=("avx2",),
        elements_per_iter=8,
        asm_source="\n".join(lines),
        hot_loop_asm=hot_loop,
        metadata={"kind": "swizzle4", "perm": spec.perm, "const_vals": spec.const_vals},
    )


# ===========================================================================
# Family B2: General 4-Channel Alpha Premultiply (AVX2 VPMULLW)
# ===========================================================================


def synth_alpha_premul(
    spec: AlphaPremulSpec,
    symbol: Optional[str] = None,
) -> PixelKernel:
    """Synthesize AVX2 8-pixel (32B/iter) bit-exact 4-channel alpha premultiply."""
    sym = symbol or spec.symbol
    al = spec.alpha_lane
    a0_lo, a0_hi = 2 * al, 2 * al + 1
    a1_lo, a1_hi = 8 + 2 * al, 8 + 2 * al + 1
    abcast16 = [a0_lo, a0_hi] * 4 + [a1_lo, a1_hi] * 4
    abcast32 = abcast16 + abcast16

    blend_imm = (1 << al) | (1 << (4 + al))
    bias_val = 128 if spec.mode == "exact_div255" else spec.bias
    bias32 = list(struct.pack("<16H", *([bias_val] * 16)))

    def emit_half(reg_in: str, reg_a: str, reg_p: str) -> List[str]:
        out = [
            f"    vpshufb {reg_a}, {reg_in}, ymm13",
            f"    vpmullw {reg_p}, {reg_in}, {reg_a}",
        ]
        if spec.mode == "shift8":
            if bias_val != 0:
                out.append(f"    vpaddw {reg_p}, {reg_p}, ymm14")
            out.append(f"    vpsrlw {reg_p}, {reg_p}, 8")
        else:
            out.append(f"    vpaddw {reg_p}, {reg_p}, ymm14")
            out.append(f"    vpsrlw {reg_a}, {reg_p}, 8")
            out.append(f"    vpaddw {reg_p}, {reg_p}, {reg_a}")
            out.append(f"    vpsrlw {reg_p}, {reg_p}, 8")
        out.append(f"    vpblendw {reg_in}, {reg_p}, {reg_in}, 0x{blend_imm:02x}")
        return out

    loop_lines = [
        ".Lvec8:",
        "    vmovdqu ymm0, [rsi]",
        "    vpmovzxbw ymm1, xmm0",
        "    vextracti128 xmm2, ymm0, 1",
        "    vpmovzxbw ymm2, xmm2",
        *emit_half("ymm1", "ymm3", "ymm4"),
        *emit_half("ymm2", "ymm5", "ymm6"),
        "    vpackuswb ymm1, ymm1, ymm2",
        "    vpermq ymm1, ymm1, 0xd8",
        "    vmovdqu [rdi], ymm1",
        "    add rsi, 32",
        "    add rdi, 32",
        "    dec r10",
        "    jne .Lvec8",
        "    vzeroupper",
    ]
    hot_loop = "\n".join(loop_lines)

    tail_lines = [
        ".Ltail:",
        f"    movzx r8d, byte ptr [rsi + {al}]" if al > 0 else "    movzx r8d, byte ptr [rsi]",
    ]
    for k in range(4):
        off = f" + {k}" if k > 0 else ""
        if k == al:
            tail_lines.append(f"    mov byte ptr [rdi{off}], r8b")
        else:
            tail_lines.append(f"    movzx eax, byte ptr [rsi{off}]")
            tail_lines.append("    imul eax, r8d")
            if spec.mode == "shift8":
                if bias_val != 0:
                    tail_lines.append(f"    add eax, {bias_val}")
                tail_lines.append("    shr eax, 8")
            else:
                tail_lines.append("    add eax, 128")
                tail_lines.append("    mov ecx, eax")
                tail_lines.append("    shr ecx, 8")
                tail_lines.append("    add eax, ecx")
                tail_lines.append("    shr eax, 8")
            tail_lines.append(f"    mov byte ptr [rdi{off}], al")
    tail_lines.extend([
        "    add rsi, 4",
        "    add rdi, 4",
        "    dec r9",
        "    jne .Ltail",
    ])

    lines = [
        "    mov r10, rdx",
        "    shr r10, 3",
        "    mov r9, rdx",
        "    and r9, 7",
        "    test r10, r10",
        "    je .Ltail_check",
        "    vmovdqu ymm13, [rip + .Labcast]",
    ]
    if spec.mode == "exact_div255" or bias_val != 0:
        lines.append("    vmovdqu ymm14, [rip + .Lbias16]")
    lines.append(hot_loop)
    lines.extend([
        ".Ltail_check:",
        "    test r9, r9",
        "    je .Ldone",
        *tail_lines,
        ".Ldone:",
        "    ret",
        ".Labcast:",
        f"    .byte {_fmt_bytes(abcast32)}",
    ])
    if spec.mode == "exact_div255" or bias_val != 0:
        lines.append(".Lbias16:")
        lines.append(f"    .byte {_fmt_bytes(bias32)}")

    return _mk_kernel(
        family=spec.family,
        symbol=sym,
        required_features=("avx2",),
        elements_per_iter=8,
        asm_source="\n".join(lines),
        hot_loop_asm=hot_loop,
        metadata={"kind": "alpha_premul", "alpha_lane": al, "mode": spec.mode, "bias": bias_val},
    )


# ===========================================================================
# Family B3: General 1D FIR & PNG-Style Scanline Filters (AVX2 64B/iter!)
# ===========================================================================


def synth_scanline_filter(
    spec: ScanlineFilterSpec,
    symbol: Optional[str] = None,
) -> PixelKernel:
    """Synthesize AVX2 scanline filter kernel (2x-unrolled 64B/iter + 32B + tail, or 8B FIR2)."""
    sym = symbol or spec.symbol

    if spec.mode in ("add_wrap", "sub_wrap"):
        vop = "vpaddb" if spec.mode == "add_wrap" else "vpsubb"
        sop = "add" if spec.mode == "add_wrap" else "sub"
        loop_lines = [
            ".Lvec64:",
            "    vmovdqu ymm0, [rsi]",
            "    vmovdqu ymm1, [rdx]",
            "    vmovdqu ymm2, [rsi + 32]",
            "    vmovdqu ymm3, [rdx + 32]",
            f"    {vop} ymm0, ymm0, ymm1",
            f"    {vop} ymm2, ymm2, ymm3",
            "    vmovdqu [rdi], ymm0",
            "    vmovdqu [rdi + 32], ymm2",
            "    add rsi, 64",
            "    add rdx, 64",
            "    add rdi, 64",
            "    dec r10",
            "    jne .Lvec64",
        ]
        hot_loop = "\n".join(loop_lines)
        lines = [
            "    mov r10, rcx",
            "    shr r10, 6",
            "    mov r9, rcx",
            "    and r9, 63",
            "    test r10, r10",
            "    je .Lvec32_check",
            hot_loop,
            ".Lvec32_check:",
            "    cmp r9, 32",
            "    jb .Lvzu_check",
            "    vmovdqu ymm0, [rsi]",
            "    vmovdqu ymm1, [rdx]",
            f"    {vop} ymm0, ymm0, ymm1",
            "    vmovdqu [rdi], ymm0",
            "    add rsi, 32",
            "    add rdx, 32",
            "    add rdi, 32",
            "    sub r9, 32",
            ".Lvzu_check:",
            "    vzeroupper",
            "    test r9, r9",
            "    je .Ldone",
            ".Ltail:",
            "    movzx eax, byte ptr [rsi]",
            "    movzx r8d, byte ptr [rdx]",
            f"    {sop} eax, r8d",
            "    mov byte ptr [rdi], al",
            "    add rsi, 1",
            "    add rdx, 1",
            "    add rdi, 1",
            "    dec r9",
            "    jne .Ltail",
            ".Ldone:",
            "    ret",
        ]
        return _mk_kernel(
            family=spec.family,
            symbol=sym,
            required_features=("avx2",),
            elements_per_iter=64,
            asm_source="\n".join(lines),
            hot_loop_asm=hot_loop,
            metadata={"kind": "scanline_filter", "mode": spec.mode},
        )

    if spec.mode in ("avg_floor_sub", "avg_floor_add"):
        vop = "vpsubb" if spec.mode == "avg_floor_sub" else "vpaddb"
        sop = "sub" if spec.mode == "avg_floor_sub" else "add"
        mask7f = [0x7F] * 32
        loop_lines = [
            ".Lvec64:",
            "    vmovdqu ymm0, [rsi]",
            "    vmovdqu ymm1, [rdx]",
            "    vmovdqu ymm2, [rcx]",
            "    vmovdqu ymm5, [rsi + 32]",
            "    vmovdqu ymm6, [rdx + 32]",
            "    vmovdqu ymm7, [rcx + 32]",
            "    vpand ymm3, ymm1, ymm2",
            "    vpxor ymm4, ymm1, ymm2",
            "    vpand ymm8, ymm6, ymm7",
            "    vpxor ymm9, ymm6, ymm7",
            "    vpsrlw ymm4, ymm4, 1",
            "    vpsrlw ymm9, ymm9, 1",
            "    vpand ymm4, ymm4, ymm15",
            "    vpand ymm9, ymm9, ymm15",
            "    vpaddb ymm3, ymm3, ymm4",
            "    vpaddb ymm8, ymm8, ymm9",
            f"    {vop} ymm0, ymm0, ymm3",
            f"    {vop} ymm5, ymm5, ymm8",
            "    vmovdqu [rdi], ymm0",
            "    vmovdqu [rdi + 32], ymm5",
            "    add rsi, 64",
            "    add rdx, 64",
            "    add rcx, 64",
            "    add rdi, 64",
            "    dec r10",
            "    jne .Lvec64",
        ]
        hot_loop = "\n".join(loop_lines)
        lines = [
            "    mov r10, r8",
            "    shr r10, 6",
            "    mov r9, r8",
            "    and r9, 63",
            "    cmp r8, 32",
            "    jb .Ltail_check",
            "    vmovdqu ymm15, [rip + .Lmask7f]",
            "    test r10, r10",
            "    je .Lvec32_rem",
            hot_loop,
            ".Lvec32_rem:",
            "    cmp r9, 32",
            "    jb .Lvzu_done",
            "    vmovdqu ymm0, [rsi]",
            "    vmovdqu ymm1, [rdx]",
            "    vmovdqu ymm2, [rcx]",
            "    vpand ymm3, ymm1, ymm2",
            "    vpxor ymm4, ymm1, ymm2",
            "    vpsrlw ymm4, ymm4, 1",
            "    vpand ymm4, ymm4, ymm15",
            "    vpaddb ymm3, ymm3, ymm4",
            f"    {vop} ymm0, ymm0, ymm3",
            "    vmovdqu [rdi], ymm0",
            "    add rsi, 32",
            "    add rdx, 32",
            "    add rcx, 32",
            "    add rdi, 32",
            "    sub r9, 32",
            ".Lvzu_done:",
            "    vzeroupper",
            ".Ltail_check:",
            "    test r9, r9",
            "    je .Ldone",
            ".Ltail:",
            "    movzx eax, byte ptr [rdx]",
            "    movzx r11d, byte ptr [rcx]",
            "    add eax, r11d",
            "    shr eax, 1",
            "    movzx r11d, byte ptr [rsi]",
            f"    {sop} r11d, eax",
            "    mov byte ptr [rdi], r11b",
            "    add rsi, 1",
            "    add rdx, 1",
            "    add rcx, 1",
            "    add rdi, 1",
            "    dec r9",
            "    jne .Ltail",
            ".Ldone:",
            "    ret",
            ".Lmask7f:",
            f"    .byte {_fmt_bytes(mask7f)}",
        ]
        return _mk_kernel(
            family=spec.family,
            symbol=sym,
            required_features=("avx2",),
            elements_per_iter=64,
            asm_source="\n".join(lines),
            hot_loop_asm=hot_loop,
            metadata={"kind": "scanline_filter", "mode": spec.mode},
        )

    # Mode == "fir2"
    i32_consts: Dict[int, str] = {}

    def clbl(v: int) -> str:
        u = _u32(v)
        if u not in i32_consts:
            i32_consts[u] = f".Lf32_{len(i32_consts)}"
        return i32_consts[u]

    c0 = _i32(spec.coeff0)
    c1 = _i32(spec.coeff1)
    bv = _i32(spec.bias)
    sh = spec.shift
    step = spec.step

    loop_lines = [
        ".Lvec8:",
        "    vpmovzxbd ymm0, qword ptr [rsi]",
        f"    vpmovzxbd ymm1, qword ptr [rsi + {step}]",
    ]
    if bv == 0:
        loop_lines.append("    vpxor ymm4, ymm4, ymm4")
    else:
        loop_lines.append(f"    vpbroadcastd ymm4, dword ptr [rip + {clbl(bv)}]")
    for idx, cv in ((0, c0), (1, c1)):
        if cv == 0:
            continue
        if cv == 1:
            loop_lines.append(f"    vpaddd ymm4, ymm4, ymm{idx}")
        elif cv == -1:
            loop_lines.append(f"    vpsubd ymm4, ymm4, ymm{idx}")
        else:
            loop_lines.append(f"    vpbroadcastd ymm10, dword ptr [rip + {clbl(cv)}]")
            loop_lines.append(f"    vpmulld ymm10, ymm{idx}, ymm10")
            loop_lines.append("    vpaddd ymm4, ymm4, ymm10")
    if sh > 0:
        loop_lines.append(f"    vpsrad ymm4, ymm4, {sh}")
    if spec.wrap_u8:
        loop_lines.append(f"    vpbroadcastd ymm10, dword ptr [rip + {clbl(0xFF)}]")
        loop_lines.append("    vpand ymm4, ymm4, ymm10")
    loop_lines.extend([
        "    vpackssdw ymm4, ymm4, ymm4",
        "    vpackuswb ymm4, ymm4, ymm4",
        "    vextracti128 xmm8, ymm4, 1",
        "    vpunpckldq xmm4, xmm4, xmm8",
        "    vmovq [rdi], xmm4",
        "    add rsi, 8",
        "    add rdi, 8",
        "    dec r10",
        "    jne .Lvec8",
        "    vzeroupper",
    ])
    hot_loop = "\n".join(loop_lines)

    tail_lines = [
        ".Ltail:",
        f"    mov eax, {bv}",
    ]
    for off, cv in ((0, c0), (step, c1)):
        if cv == 0:
            continue
        mem = f"[rsi + {off}]" if off > 0 else "[rsi]"
        tail_lines.append(f"    movzx r10d, byte ptr {mem}")
        if cv == 1:
            tail_lines.append("    add eax, r10d")
        elif cv == -1:
            tail_lines.append("    sub eax, r10d")
        else:
            tail_lines.append(f"    imul r10d, r10d, {cv}")
            tail_lines.append("    add eax, r10d")
    if sh > 0:
        tail_lines.append(f"    sar eax, {sh}")
    if not spec.wrap_u8:
        tail_lines.extend([
            "    xor r11d, r11d",
            "    cmp eax, 0",
            "    cmovl eax, r11d",
            "    mov r11d, 255",
            "    cmp eax, 255",
            "    cmovg eax, r11d",
        ])
    tail_lines.extend([
        "    mov byte ptr [rdi], al",
        "    add rsi, 1",
        "    add rdi, 1",
        "    dec r9",
        "    jne .Ltail",
    ])

    lines = [
        "    mov r10, rdx",
        "    shr r10, 3",
        "    mov r9, rdx",
        "    and r9, 7",
        "    test r10, r10",
        "    je .Ltail_check",
        hot_loop,
        ".Ltail_check:",
        "    test r9, r9",
        "    je .Ldone",
        *tail_lines,
        ".Ldone:",
        "    ret",
    ]
    if i32_consts:
        lines.append("    .p2align 2")
        for uval, lbl in i32_consts.items():
            lines.append(f"{lbl}:")
            lines.append(f"    .long 0x{uval:08x}")

    return _mk_kernel(
        family=spec.family,
        symbol=sym,
        required_features=("avx2",),
        elements_per_iter=8,
        asm_source="\n".join(lines),
        hot_loop_asm=hot_loop,
        metadata={"kind": "scanline_filter", "mode": "fir2", "step": step},
    )


# ===========================================================================
# Family C: General 8-Point & 8x8 Separable Fixed-Point Linear Transform (AVX2)
#   With general symbolic even/odd row-pair factoring (zero hardcoding!)
# ===========================================================================


def _emit_transpose_8x8_ymm0_7_to_8_15() -> List[str]:
    """In-register AVX2 8x8 32-bit transpose: ymm0..ymm7 -> ymm8..ymm15."""
    return [
        "    vpunpckldq ymm8, ymm0, ymm1",
        "    vpunpckhdq ymm9, ymm0, ymm1",
        "    vpunpckldq ymm10, ymm2, ymm3",
        "    vpunpckhdq ymm11, ymm2, ymm3",
        "    vpunpckldq ymm12, ymm4, ymm5",
        "    vpunpckhdq ymm13, ymm4, ymm5",
        "    vpunpckldq ymm14, ymm6, ymm7",
        "    vpunpckhdq ymm15, ymm6, ymm7",
        "    vpunpcklqdq ymm0, ymm8, ymm10",
        "    vpunpckhqdq ymm1, ymm8, ymm10",
        "    vpunpcklqdq ymm2, ymm9, ymm11",
        "    vpunpckhqdq ymm3, ymm9, ymm11",
        "    vpunpcklqdq ymm4, ymm12, ymm14",
        "    vpunpckhqdq ymm5, ymm12, ymm14",
        "    vpunpcklqdq ymm6, ymm13, ymm15",
        "    vpunpckhqdq ymm7, ymm13, ymm15",
        "    vperm2i128 ymm8, ymm0, ymm4, 0x20",
        "    vperm2i128 ymm12, ymm0, ymm4, 0x31",
        "    vperm2i128 ymm9, ymm1, ymm5, 0x20",
        "    vperm2i128 ymm13, ymm1, ymm5, 0x31",
        "    vperm2i128 ymm10, ymm2, ymm6, 0x20",
        "    vperm2i128 ymm14, ymm2, ymm6, 0x31",
        "    vperm2i128 ymm11, ymm3, ymm7, 0x20",
        "    vperm2i128 ymm15, ymm3, ymm7, 0x31",
    ]


def _find_symmetric_row_pairs(M: Tuple[Tuple[int, ...], ...]) -> List[Tuple[int, Optional[int], List[int], List[int]]]:
    """Generically discover pairs of rows (k, k') with |M[k'][j]| == |M[k][j]| for all j.

    When matched, splits columns into `pos_js` (M[k'][j] == M[k][j]) and `neg_js`
    (M[k'][j] == -M[k][j]) so BOTH rows are computed with HALF the multiplications:
      `row_k  = E + O`,  `row_k' = E - O`!
    Works for DCT, IDCT, Hadamard, Haar, DST — ZERO hardcoded constants!
    """
    used = [False] * 8
    plan: List[Tuple[int, Optional[int], List[int], List[int]]] = []
    for k in range(8):
        if used[k]:
            continue
        used[k] = True
        partner: Optional[int] = None
        pos_js: List[int] = []
        neg_js: List[int] = []
        for k2 in range(k + 1, 8):
            if used[k2]:
                continue
            pjs, njs = [], []
            ok = True
            for j in range(8):
                a, b = _i32(M[k][j]), _i32(M[k2][j])
                if a == 0 and b == 0:
                    continue
                if a == b:
                    pjs.append(j)
                elif a == -b:
                    njs.append(j)
                else:
                    ok = False
                    break
            if ok and (pjs or njs):
                partner = k2
                pos_js, neg_js = pjs, njs
                used[k2] = True
                break
        if partner is not None:
            plan.append((k, partner, pos_js, neg_js))
        else:
            plan.append((k, None, [j for j in range(8) if _i32(M[k][j]) != 0], []))
    return plan


def synth_linear_transform_8(
    spec: LinearTransform8Spec,
    symbol: Optional[str] = None,
) -> PixelKernel:
    """Synthesize AVX2 8-row-parallel 8x8 separable (or 1D 8-point) linear transform."""
    sym = symbol or spec.symbol
    M = spec.matrix
    i32_consts: Dict[int, str] = {}
    bytes32_consts: List[Tuple[str, List[int]]] = []

    def clbl(v: int) -> str:
        u = _u32(v)
        if u not in i32_consts:
            i32_consts[u] = f".Lm32_{len(i32_consts)}"
        return i32_consts[u]

    trunc_d2w_lbl: Optional[str] = None
    if spec.out_bits == 16 and not spec.clamp_out:
        m16 = [0, 1, 4, 5, 8, 9, 12, 13, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80]
        trunc_d2w_lbl = ".Ltrunc_d2w"
        bytes32_consts.append((trunc_d2w_lbl, m16 + m16))

    in_row_bytes = 16 if spec.in_bits == 16 else 32
    out_row_bytes = {8: 8, 16: 16, 32: 32}[spec.out_bits]
    row_plan = _find_symmetric_row_pairs(M)

    def emit_lin_comb(dst_reg: str, tmp_reg: str, k: int, js: Sequence[int], src_base: int = 8) -> List[str]:
        out: List[str] = []
        first = True
        for j in js:
            c = _i32(M[k][j])
            if c == 0:
                continue
            sreg = f"ymm{src_base + j}"
            if first:
                if c == 1:
                    out.append(f"    vmovdqa {dst_reg}, {sreg}")
                elif c == -1:
                    out.append(f"    vpxor {dst_reg}, {dst_reg}, {dst_reg}")
                    out.append(f"    vpsubd {dst_reg}, {dst_reg}, {sreg}")
                else:
                    out.append(f"    vpbroadcastd {tmp_reg}, dword ptr [rip + {clbl(c)}]")
                    out.append(f"    vpmulld {dst_reg}, {sreg}, {tmp_reg}")
                first = False
            else:
                if c == 1:
                    out.append(f"    vpaddd {dst_reg}, {dst_reg}, {sreg}")
                elif c == -1:
                    out.append(f"    vpsubd {dst_reg}, {dst_reg}, {sreg}")
                else:
                    out.append(f"    vpbroadcastd {tmp_reg}, dword ptr [rip + {clbl(c)}]")
                    out.append(f"    vpmulld {tmp_reg}, {sreg}, {tmp_reg}")
                    out.append(f"    vpaddd {dst_reg}, {dst_reg}, {tmp_reg}")
        if first:
            out.append(f"    vpxor {dst_reg}, {dst_reg}, {dst_reg}")
        return out

    def emit_store_row(k: int, src_reg: str = "ymm0") -> List[str]:
        off = out_row_bytes * k
        mem = f"[rdi + {off}]" if off > 0 else "[rdi]"
        if spec.out_bits == 32:
            return [f"    vmovdqu {mem}, {src_reg}"]
        if spec.out_bits == 16:
            if spec.clamp_out:
                return [
                    f"    vpackssdw ymm0, {src_reg}, {src_reg}",
                    "    vpermq ymm0, ymm0, 0xd8",
                    f"    vmovdqu {mem}, xmm0",
                ]
            return [
                f"    vmovdqu ymm1, [rip + {trunc_d2w_lbl}]",
                f"    vpshufb ymm0, {src_reg}, ymm1",
                "    vpermq ymm0, ymm0, 0xd8",
                f"    vmovdqu {mem}, xmm0",
            ]
        return [
            f"    vpackssdw ymm0, {src_reg}, {src_reg}",
            "    vpackuswb ymm0, ymm0, ymm0",
            "    vextracti128 xmm1, ymm0, 1",
            "    vpunpckldq xmm0, xmm0, xmm1",
            f"    vmovq {mem}, xmm0",
        ]

    def emit_pass(biases: Tuple[int, ...], shift: int, store_to_stack: bool) -> List[str]:
        out: List[str] = []
        for k, k2, pjs, njs in row_plan:
            if k2 is None:
                out.extend(emit_lin_comb("ymm0", "ymm1", k, pjs))
                bk = _i32(biases[k])
                if bk != 0:
                    out.append(f"    vpbroadcastd ymm1, dword ptr [rip + {clbl(bk)}]")
                    out.append("    vpaddd ymm0, ymm0, ymm1")
                if shift > 0:
                    out.append(f"    vpsrad ymm0, ymm0, {shift}")
                if store_to_stack:
                    smem = f"[rsp + {32 * k}]" if k > 0 else "[rsp]"
                    out.append(f"    vmovdqu {smem}, ymm0")
                else:
                    out.extend(emit_store_row(k, "ymm0"))
            else:
                # Factored pair (k, k2): ymm2 = E, ymm3 = O -> ymm0 = E + O + bk, ymm4 = E - O + bk2!
                out.extend(emit_lin_comb("ymm2", "ymm1", k, pjs))
                out.extend(emit_lin_comb("ymm3", "ymm1", k, njs))
                out.append("    vpaddd ymm0, ymm2, ymm3")
                out.append("    vpsubd ymm4, ymm2, ymm3")
                bk = _i32(biases[k])
                bk2 = _i32(biases[k2])
                if bk != 0 and bk == bk2:
                    out.append(f"    vpbroadcastd ymm1, dword ptr [rip + {clbl(bk)}]")
                    out.append("    vpaddd ymm0, ymm0, ymm1")
                    out.append("    vpaddd ymm4, ymm4, ymm1")
                else:
                    if bk != 0:
                        out.append(f"    vpbroadcastd ymm1, dword ptr [rip + {clbl(bk)}]")
                        out.append("    vpaddd ymm0, ymm0, ymm1")
                    if bk2 != 0:
                        out.append(f"    vpbroadcastd ymm1, dword ptr [rip + {clbl(bk2)}]")
                        out.append("    vpaddd ymm4, ymm4, ymm1")
                if shift > 0:
                    out.append(f"    vpsrad ymm0, ymm0, {shift}")
                    out.append(f"    vpsrad ymm4, ymm4, {shift}")
                if store_to_stack:
                    smem1 = f"[rsp + {32 * k}]" if k > 0 else "[rsp]"
                    smem2 = f"[rsp + {32 * k2}]" if k2 > 0 else "[rsp]"
                    out.append(f"    vmovdqu {smem1}, ymm0")
                    out.append(f"    vmovdqu {smem2}, ymm4")
                else:
                    out.extend(emit_store_row(k, "ymm0"))
                    out.extend(emit_store_row(k2, "ymm4"))
        return out

    if spec.separable_2d:
        loop_lines: List[str] = [".Lblk:"]
        for r in range(8):
            off = in_row_bytes * r
            mem = f"[rsi + {off}]" if off > 0 else "[rsi]"
            if spec.in_bits == 16:
                loop_lines.append(f"    vpmovsxwd ymm{r}, xmmword ptr {mem}")
            else:
                loop_lines.append(f"    vmovdqu ymm{r}, {mem}")
        loop_lines.extend(_emit_transpose_8x8_ymm0_7_to_8_15())
        loop_lines.extend(emit_pass(spec.row_bias, spec.row_shift, store_to_stack=True))
        for k in range(8):
            smem = f"[rsp + {32 * k}]" if k > 0 else "[rsp]"
            loop_lines.append(f"    vmovdqu ymm{k}, {smem}")
        loop_lines.extend(_emit_transpose_8x8_ymm0_7_to_8_15())
        loop_lines.extend(emit_pass(spec.col_bias, spec.col_shift, store_to_stack=False))
        loop_lines.extend([
            f"    add rsi, {8 * in_row_bytes}",
            f"    add rdi, {8 * out_row_bytes}",
            "    dec rdx",
            "    jne .Lblk",
            "    vzeroupper",
        ])
        hot_loop = "\n".join(loop_lines)
        lines = [
            "    test rdx, rdx",
            "    je .Ldone",
            "    sub rsp, 256",
            hot_loop,
            "    add rsp, 256",
            ".Ldone:",
            "    ret",
        ]
        elems_per_iter = 64
    else:
        col_lbls: List[str] = []
        for j in range(8):
            col_vals = [_u32(M[k][j]) for k in range(8)]
            col_bytes = list(struct.pack("<8I", *col_vals))
            lbl = f".Lmcol_{j}"
            bytes32_consts.append((lbl, col_bytes))
            col_lbls.append(lbl)
        rb_bytes = list(struct.pack("<8I", *[_u32(b) for b in spec.row_bias]))
        rb_lbl = ".Lrbias_8"
        bytes32_consts.append((rb_lbl, rb_bytes))

        loop_lines = [
            ".Lblk1d:",
            f"    vmovdqu ymm0, [rip + {rb_lbl}]",
        ]
        for j in range(8):
            if all(_i32(M[k][j]) == 0 for k in range(8)):
                continue
            off = (2 if spec.in_bits == 16 else 4) * j
            mem = f"[rsi + {off}]" if off > 0 else "[rsi]"
            if spec.in_bits == 16:
                loop_lines.append(f"    movsx eax, word ptr {mem}")
                loop_lines.append("    vmovd xmm1, eax")
                loop_lines.append("    vpbroadcastd ymm1, xmm1")
            else:
                loop_lines.append(f"    vpbroadcastd ymm1, dword ptr {mem}")
            loop_lines.append(f"    vmovdqu ymm2, [rip + {col_lbls[j]}]")
            loop_lines.append("    vpmulld ymm1, ymm1, ymm2")
            loop_lines.append("    vpaddd ymm0, ymm0, ymm1")
        if spec.row_shift > 0:
            loop_lines.append(f"    vpsrad ymm0, ymm0, {spec.row_shift}")
        loop_lines.extend(emit_store_row(0, "ymm0"))
        loop_lines.extend([
            f"    add rsi, {in_row_bytes}",
            f"    add rdi, {out_row_bytes}",
            "    dec rdx",
            "    jne .Lblk1d",
            "    vzeroupper",
        ])
        hot_loop = "\n".join(loop_lines)
        lines = [
            "    test rdx, rdx",
            "    je .Ldone",
            hot_loop,
            ".Ldone:",
            "    ret",
        ]
        elems_per_iter = 8

    if i32_consts or bytes32_consts:
        lines.append("    .p2align 2")
        for uval, lbl in i32_consts.items():
            lines.append(f"{lbl}:")
            lines.append(f"    .long 0x{uval:08x}")
        for lbl, b32 in bytes32_consts:
            lines.append(f"{lbl}:")
            lines.append(f"    .byte {_fmt_bytes(b32)}")

    return _mk_kernel(
        family=spec.family,
        symbol=sym,
        required_features=("avx2",),
        elements_per_iter=elems_per_iter,
        asm_source="\n".join(lines),
        hot_loop_asm=hot_loop,
        metadata={
            "kind": "linear_transform_8",
            "separable_2d": spec.separable_2d,
            "in_bits": spec.in_bits,
            "out_bits": spec.out_bits,
            "clamp_out": spec.clamp_out,
        },
    )


def synth_pixel_kernel(spec: PixelSpec, symbol: Optional[str] = None) -> PixelKernel:
    """Unified dispatcher synthesizing any Family A / B / C kernel."""
    if isinstance(spec, AffinePixelSpec):
        return synth_affine_pixel(spec, symbol=symbol)
    if isinstance(spec, Swizzle4Spec):
        return synth_swizzle4(spec, symbol=symbol)
    if isinstance(spec, AlphaPremulSpec):
        return synth_alpha_premul(spec, symbol=symbol)
    if isinstance(spec, ScanlineFilterSpec):
        return synth_scanline_filter(spec, symbol=symbol)
    if isinstance(spec, LinearTransform8Spec):
        return synth_linear_transform_8(spec, symbol=symbol)
    raise ValueError(f"unsupported PixelSpec: {spec!r}")

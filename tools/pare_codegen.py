"""Pare code generator — bounded-I-cache compact-tiered Rust/AVX2 + verified Rattle leaves.

Implements PR 2's Dispatch Diet & Zero-Cost-Fallback architecture:
1. Frameless fast path: puts the slice-length mismatch panic inside a `#[cold] #[inline(never)]`
   helper so N=1 and short calls incur ZERO stack-frame setup (`sub rsp` / `push`).
2. Compile-time AVX2 gating (`#[cfg(target_feature = "avx2")]`) avoiding per-call
   `is_x86_feature_detected!` atomic checks on native builds, with safe fallback elsewhere.
3. Bounded-I-cache 3-tier runtime body (<= 1.5 KiB .text, NO 64-arm jump table!):
   - N == 0: immediate return
   - N == 1: single frameless inline scalar op
   - N in 2..=3: scalar loop
   - N in 4..=15: 128-bit XMM loop (4 elements = 16 bytes) + scalar tail
     (eliminates Intel Raptor Cove split-cacheline STLF stalls at N=8, dst_mod64=48!)
   - N >= 16: 256-bit AVX2 4x-unrolled 32-word loop + 8-word + 4-word XMM + scalar tail
4. Optional Z3-proved abductive collapse guards (executed STRICTLY AFTER equal-length check!):
   - NOOP (e.g. k == 0 or k >= 0xFFFF_FFF8 on threshold) -> immediate return!
   - FILL (e.g. k == 0 on distance) -> dst.fill(val) (zero memory reads!)
   - COPY_SRC (e.g. k == u32::MAX on blend, or stock reconciliation) -> dst.copy_from_slice(src)
   - Strength-reduced point/pow2 fast paths when N >= 16!
5. Compile-time `apply_fixed<const N: usize>` and `apply_const_key<const K: u32>` entry points
   with zero runtime dispatch overhead.
6. Optional linked Rattle/AnTT verified assembly leaves (`rattle_pare4`, `rattle_pare8`,
   `rattle_scheduled`) with exact symbol naming for post-link ELF verification.
"""

from __future__ import annotations

import hashlib
import json

import pare_superopt as ps
import synth_codegen as sc

MASK = (1 << 32) - 1


def rattle_symbol(expr, variant: str) -> str:
    tag = hashlib.sha256(json.dumps(expr, separators=(",", ":")).encode()).hexdigest()[:24]
    return f"pare_rattle_{tag}_{variant}"


def _cold_guard_fn() -> str:
    return """
#[cold]
#[inline(never)]
fn __pare_length_mismatch(dst_len: usize, src_len: usize) -> ! {
    panic!("assertion `left == right` failed: slice lengths differ ({dst_len} != {src_len})");
}
"""


def _len_check(has_src: bool) -> str:
    if not has_src:
        return ""
    return "if dst.len() != src.len() { __pare_length_mismatch(dst.len(), src.len()); }"


def _emit_vector_body(plan, width: int, idx_var: str = "j", offset_elems: int = 0) -> str:
    """Emit one vector load/compute/store at `idx_var + offset_elems` with DAG CSE."""
    bits = 32 * width
    prefix = "_mm_" if bits == 128 else f"_mm{bits}_"
    lines = []
    seen = {}
    off_expr = f"{idx_var} + {offset_elems}" if offset_elems else idx_var

    def emit(e):
        key = str(e)
        if key in seen:
            return seen[key]
        if isinstance(e, list):
            op, a, b = e
            fun = prefix + op.replace("si256", f"si{bits}")
            if op in ("slli_epi32", "srli_epi32"):
                rhs = f"{fun}::<{b}>({emit(a)})"
            else:
                rhs = f"{fun}({emit(a)}, {emit(b)})"
        elif e in ("dst", "src"):
            ptr = f"{e}.as_ptr().add({off_expr}).cast()"
            rhs = f"{prefix}loadu_si{bits}({ptr})"
        else:
            arg = "k" if e == "k" else f"{e}u32"
            rhs = f"{prefix}set1_epi32({arg} as i32)"
        name = f"v{len(seen)}"
        lines.append(f"let {name} = {rhs};")
        seen[key] = name
        return name

    result = emit(plan)
    ptr = f"dst.as_mut_ptr().add({off_expr}).cast()"
    lines.append(f"{prefix}storeu_si{bits}({ptr}, {result});")
    return "\n".join(lines)


def _emit_vector_body_hoisted(plan, width: int, offset_elems: int, hoisted: dict[str, str], prefix_id: str) -> str:
    """Emit one vector body reusing hoisted broadcast registers (`v_k`, `v_c*`)."""
    bits = 32 * width
    prefix = "_mm_" if bits == 128 else f"_mm{bits}_"
    lines = []
    seen = {}
    off_expr = f"j + {offset_elems}" if offset_elems else "j"

    def emit(e):
        if not isinstance(e, list) and e not in ("dst", "src"):
            ckey = "k" if e == "k" else f"c_{e}"
            if ckey in hoisted:
                return hoisted[ckey]
        key = str(e)
        if key in seen:
            return seen[key]
        if isinstance(e, list):
            op, a, b = e
            fun = prefix + op.replace("si256", f"si{bits}")
            if op in ("slli_epi32", "srli_epi32"):
                rhs = f"{fun}::<{b}>({emit(a)})"
            else:
                rhs = f"{fun}({emit(a)}, {emit(b)})"
        elif e in ("dst", "src"):
            ptr = f"{e}.as_ptr().add({off_expr}).cast()"
            rhs = f"{prefix}loadu_si{bits}({ptr})"
        else:
            arg = "k" if e == "k" else f"{e}u32"
            rhs = f"{prefix}set1_epi32({arg} as i32)"
        name = f"{prefix_id}_{len(seen)}"
        lines.append(f"let {name} = {rhs};")
        seen[key] = name
        return name

    result = emit(plan)
    ptr = f"dst.as_mut_ptr().add({off_expr}).cast()"
    lines.append(f"{prefix}storeu_si{bits}({ptr}, {result});")
    return "\n".join(lines)


def _collect_broadcasts(plan, width: int) -> tuple[dict[str, str], str]:
    bits = 32 * width
    prefix = "_mm_" if bits == 128 else f"_mm{bits}_"
    consts = []
    seen = set()

    def walk(e):
        if isinstance(e, list):
            if e[0] in ("slli_epi32", "srli_epi32"):
                walk(e[1])
            else:
                walk(e[1])
                walk(e[2])
        elif e not in ("dst", "src"):
            ckey = "k" if e == "k" else f"c_{e}"
            if ckey not in seen:
                seen.add(ckey)
                consts.append((ckey, e))

    walk(plan)
    mapping = {}
    lines = []
    for idx, (ckey, val) in enumerate(consts):
        vname = f"b{bits}_{idx}"
        mapping[ckey] = vname
        arg = "k" if val == "k" else f"{val}u32"
        lines.append(f"let {vname} = {prefix}set1_epi32({arg} as i32);")
    return mapping, "\n".join(lines)


def _emit_guard_shortcuts(guards: list[dict], has_src: bool, plan_fn_prefix: str = "") -> str:
    """Emit Z3-proved collapse shortcuts (always AFTER the equal-length check!)."""
    lines = []
    for g in guards:
        eff = g["effect"]
        cond = ps.guard_rust_condition(g["guard"])
        if eff == "noop":
            lines.append(f"if {cond} {{ return; }}")
        elif eff == "fill":
            val = g["expr"]
            if type(val) is int:
                lines.append(
                    f"if {cond} {{ if n == 1 {{ unsafe {{ *dst.get_unchecked_mut(0) = {val}u32; }} return; }} dst.fill({val}u32); return; }}"
                )
            elif val == "k":
                lines.append(
                    f"if {cond} {{ if n == 1 {{ unsafe {{ *dst.get_unchecked_mut(0) = k; }} return; }} dst.fill(k); return; }}"
                )
        elif eff == "copy_src" and has_src:
            lines.append(
                f"if {cond} {{ if n == 1 {{ unsafe {{ *dst.get_unchecked_mut(0) = *src.get_unchecked(0); }} return; }} dst.copy_from_slice(src); return; }}"
            )
        elif eff == "read_modify_write" and g["name"] == "k_one":
            # Only branch to multiply-free k==1 fast path on slices >= 16 words so N=1 stays branchless!
            lines.append(f"if dst.len() >= 16 && {cond} {{ {plan_fn_prefix}fast_k_one(dst, src, k); return; }}")
    return "\n    ".join(lines)


def _emit_vector_compute(plan, width: int, offset_elems: int, hoisted: dict[str, str], prefix_id: str) -> tuple[str, str]:
    """Emit vector loads + ALU only (no store), returning (code_str, result_var_name) for 4x stage interleaving."""
    bits = 32 * width
    prefix = "_mm_" if bits == 128 else f"_mm{bits}_"
    lines = []
    seen = {}
    off_expr = f"j + {offset_elems}" if offset_elems else "j"

    def emit(e):
        if not isinstance(e, list) and e not in ("dst", "src"):
            ckey = "k" if e == "k" else f"c_{e}"
            if ckey in hoisted:
                return hoisted[ckey]
        key = str(e)
        if key in seen:
            return seen[key]
        if isinstance(e, list):
            op, a, b = e
            fun = prefix + op.replace("si256", f"si{bits}")
            if op in ("slli_epi32", "srli_epi32"):
                rhs = f"{fun}::<{b}>({emit(a)})"
            else:
                rhs = f"{fun}({emit(a)}, {emit(b)})"
        elif e in ("dst", "src"):
            ptr = f"{e}.as_ptr().add({off_expr}).cast()"
            rhs = f"{prefix}loadu_si{bits}({ptr})"
        else:
            arg = "k" if e == "k" else f"{e}u32"
            rhs = f"{prefix}set1_epi32({arg} as i32)"
        name = f"{prefix_id}_{len(seen)}"
        lines.append(f"let {name} = {rhs};")
        seen[key] = name
        return name

    result = emit(plan)
    return "\n".join(lines), result


def _emit_4x_interleaved(plan, width: int, hoisted: dict[str, str], tag: str) -> str:
    """Emit 4 independent vectors with ALL loads+compute before ALL 4 stores (matches LLVM/Rattle ILP!)."""
    bits = 32 * width
    prefix = "_mm_" if bits == 128 else f"_mm{bits}_"
    computes = []
    stores = []
    for g in range(4):
        off = width * g
        code, res = _emit_vector_compute(plan, width, off, hoisted, f"{tag}{g}")
        computes.append(code)
        off_expr = f"j + {off}" if off else "j"
        stores.append(f"{prefix}storeu_si{bits}(dst.as_mut_ptr().add({off_expr}).cast(), {res});")
    return "\n".join([*computes, *stores])


def _emit_2x_interleaved(plan, width: int, hoisted: dict[str, str], tag: str) -> str:
    """Emit 2 independent vectors with both loads+compute before both stores."""
    bits = 32 * width
    prefix = "_mm_" if bits == 128 else f"_mm{bits}_"
    computes = []
    stores = []
    for g in range(2):
        off = width * g
        code, res = _emit_vector_compute(plan, width, off, hoisted, f"{tag}{g}")
        computes.append(code)
        off_expr = f"j + {off}" if off else "j"
        stores.append(f"{prefix}storeu_si{bits}(dst.as_mut_ptr().add({off_expr}).cast(), {res});")
    return "\n".join([*computes, *stores])


def _emit_compact_loop_fn(fn_name: str, expr, plan, has_src: bool, include_guards_code: str = "") -> str:
    """Emit a single bounded-I-cache compact-tiered AVX2/XMM kernel (<= 1.5 KiB .text)."""
    guard = _len_check(has_src)
    src_elem = "src[i]" if has_src else "0"
    eff = ps.classify_effect(expr)

    # Pure structural collapses (unconditional, e.g. stock_reconciliation -> copy_src!)
    # Include inline N==1 fast path so glibc memcpy/memset call tax never regresses 1-word calls!
    if eff == "noop":
        return f"""
#[inline(never)]
pub fn {fn_name}(dst: &mut [u32], src: &[u32], _k: u32) {{
    {guard}
}}
"""
    if eff == "copy_src" and has_src:
        return f"""
#[inline(never)]
pub fn {fn_name}(dst: &mut [u32], src: &[u32], _k: u32) {{
    {guard}
    if dst.len() == 1 {{
        unsafe {{ *dst.get_unchecked_mut(0) = *src.get_unchecked(0); }}
        return;
    }}
    dst.copy_from_slice(src);
}}
"""
    if eff == "fill" and type(expr) is int:
        return f"""
#[inline(never)]
pub fn {fn_name}(dst: &mut [u32], src: &[u32], _k: u32) {{
    {guard}
    if dst.len() == 1 {{
        unsafe {{ *dst.get_unchecked_mut(0) = {expr}u32; }}
        return;
    }}
    dst.fill({expr}u32);
}}
"""

    b128, b128_code = _collect_broadcasts(plan, 4)
    b256, b256_code = _collect_broadcasts(plan, 8)
    xmm_body = _emit_vector_body_hoisted(plan, 4, 0, b128, "x")
    xmm_2x = _emit_2x_interleaved(plan, 4, b128, "xp")
    xmm_4x = _emit_4x_interleaved(plan, 4, b128, "xq")
    ymm_4x = _emit_4x_interleaved(plan, 8, b256, "u")
    ymm_2x = _emit_2x_interleaved(plan, 8, b256, "yp")
    ymm_1x = _emit_vector_body_hoisted(plan, 8, 0, b256, "y")
    lane_body = sc.scalar(expr)

    return f"""
#[inline(always)]
fn {fn_name}_lane(dst: u32, src: u32, k: u32) -> u32 {{
    {lane_body}
}}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn {fn_name}_avx2_inner(dst: &mut [u32], src: &[u32], k: u32) {{
    use core::arch::x86_64::*;
    let n = dst.len();
    let mut j = 0usize;
    if n < 32 {{
        // Exact 8-word fast-path: single 256-bit YMM whenever dst does NOT cross a 64B cache line
        // (`(dst & 63) <= 32`, covering 0:0, 0:16, 4:4!), else direct offset-0 2x128-bit XMM
        // (zero split-line STLF stall at dst%64==48 and zero extra dispatch hops!).
        if n == 8 {{
            if ((dst.as_ptr() as usize) & 63) <= 32 {{
                {b256_code}
                {ymm_1x}
            }} else {{
                {b128_code}
                {xmm_2x}
            }}
            return;
        }}
        {b128_code}
        if j + 16 <= n {{
            {xmm_4x}
            j += 16;
            if j == n {{ return; }}
        }}
        if j + 8 <= n {{
            {xmm_2x}
            j += 8;
            if j == n {{ return; }}
        }}
        if j + 4 <= n {{
            {xmm_body}
            j += 4;
            if j == n {{ return; }}
        }}
    }} else {{
        {b256_code}
        while j + 32 <= n {{
            {ymm_4x}
            j += 32;
        }}
        // Single-branch exit for exact multiples of 32 (N=64, 1024, 8192, 65536, 1048576)!
        if j == n {{
            return;
        }}
        if j + 16 <= n {{
            {ymm_2x}
            j += 16;
            if j == n {{ return; }}
        }}
        if j + 8 <= n {{
            {ymm_1x}
            j += 8;
            if j == n {{ return; }}
        }}
        if j + 4 <= n {{
            {b128_code}
            {xmm_body}
            j += 4;
            if j == n {{ return; }}
        }}
    }}
    // Unrolled 0..=3 scalar tail (zero loop backedge overhead on N=7, 15, 31, 257!)
    if j < n {{
        let d = *dst.get_unchecked(j);
        let s = {("*src.get_unchecked(j)" if has_src else "0u32")};
        *dst.get_unchecked_mut(j) = {fn_name}_lane(d, s, k);
        j += 1;
        if j < n {{
            let d = *dst.get_unchecked(j);
            let s = {("*src.get_unchecked(j)" if has_src else "0u32")};
            *dst.get_unchecked_mut(j) = {fn_name}_lane(d, s, k);
            j += 1;
            if j < n {{
                let d = *dst.get_unchecked(j);
                let s = {("*src.get_unchecked(j)" if has_src else "0u32")};
                *dst.get_unchecked_mut(j) = {fn_name}_lane(d, s, k);
            }}
        }}
    }}
}}

#[inline(never)]
pub fn {fn_name}(dst: &mut [u32], src: &[u32], k: u32) {{
    {guard}
    let n = dst.len();
    if n == 0 {{
        return;
    }}
    {include_guards_code}
    if n == 1 {{
        // SAFETY: n == 1 verified above and dst.len() == src.len().
        unsafe {{
            *dst.get_unchecked_mut(0) = {fn_name}_lane(*dst.get_unchecked(0), {("*src.get_unchecked(0)" if has_src else "0u32")}, k);
        }}
        return;
    }}
    if n < 4 {{
        for i in 0..n {{
            dst[i] = {fn_name}_lane(dst[i], {src_elem}, k);
        }}
        return;
    }}
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {{
        {fn_name}_avx2_inner(dst, src, k);
        return;
    }}
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    if std::is_x86_feature_detected!("avx2") {{
        unsafe {{
            {fn_name}_avx2_inner(dst, src, k);
        }}
        return;
    }}
    #[allow(unreachable_code)]
    for i in 0..n {{
        dst[i] = {fn_name}_lane(dst[i], {src_elem}, k);
    }}
}}
"""


def _emit_rattle_leaf(expr, variant: str, code: bytes, has_src: bool) -> str:
    sym = rattle_symbol(expr, variant)
    entry = f"__pare_entry_{variant}"
    guard = _len_check(has_src)
    hex_bytes = ", ".join(f"0x{b:02x}" for b in code)
    return f"""
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
core::arch::global_asm!(
    ".section .text.{sym},\\"ax\\",@progbits",
    ".p2align 5",
    ".previous",
);

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[unsafe(naked)]
#[link_section = ".text.{sym}"]
unsafe extern "sysv64" fn {entry}(
    dst: *mut u32, dst_len: usize, src: *const u32, src_len: usize, k: u32
) {{
    core::arch::naked_asm!(
        ".globl {sym}",
        ".hidden {sym}",
        ".type {sym},@function",
        "{sym}:",
        ".byte {hex_bytes}",
        ".size {sym}, . - {sym}",
    );
}}

#[inline(never)]
pub fn {variant}(dst: &mut [u32], src: &[u32], k: u32) {{
    {guard}
    #[cfg(all(target_arch = "x86_64", target_os = "linux", target_feature = "avx2"))]
    unsafe {{
        // Direct 5-byte PC-relative tail-jmp to 32B-aligned DSO-local naked Rattle leaf
        // (zero GOT load, zero stack frame, zero extra call/ret, exact STV_HIDDEN ELF bytes!)
        {entry}(dst.as_mut_ptr(), dst.len(), src.as_ptr(), src.len(), k);
        return;
    }}
    #[cfg(all(target_arch = "x86_64", target_os = "linux", not(target_feature = "avx2")))]
    if std::is_x86_feature_detected!("avx2") {{
        unsafe {{
            {entry}(dst.as_mut_ptr(), dst.len(), src.as_ptr(), src.len(), k);
        }}
        return;
    }}
    #[allow(unreachable_code)]
    reference_orig(dst, src, k);
}}
"""


def _emit_const_generic_entries(best_expr, best_plan, has_src: bool, guards: list[dict]) -> str:
    """Emit compile-time `apply_fixed<const N>` and `apply_const_key<const K>` with zero dispatch."""
    src_elem = "src[i]" if has_src else "0"
    lane_body = sc.scalar(best_expr)
    guard_arms = []
    for g in guards:
        eff = g["effect"]
        cond = ps.guard_rust_condition(g["guard"]).replace("k", "K")
        if eff == "noop":
            guard_arms.append(f"if {cond} {{ return; }}")
        elif eff == "fill" and type(g["expr"]) is int:
            guard_arms.append(f"if {cond} {{ dst.fill({g['expr']}u32); return; }}")
        elif eff == "copy_src" and has_src:
            guard_arms.append(f"if {cond} {{ dst.copy_from_slice(src); return; }}")
    guard_code = "\n    ".join(guard_arms)
    guard_len = _len_check(has_src)
    return f"""
/// Compile-time length-specialized entry point (zero runtime length dispatch).
#[inline(always)]
pub fn apply_fixed<const N: usize>(dst: &mut [u32; N], src: &[u32; N], k: u32) {{
    if N == 0 {{
        return;
    }}
    for i in 0..N {{
        let d = dst[i];
        let s = {src_elem};
        dst[i] = {{ let dst = d; let src = s; {lane_body} }};
    }}
}}

/// Compile-time key-specialized entry point (LLVM constant-folds proved collapse guards).
#[inline(always)]
pub fn apply_const_key<const K: u32>(dst: &mut [u32], src: &[u32]) {{
    {guard_len}
    {guard_code}
    compact_rewritten(dst, src, K);
}}
"""


def generate_ablation_module(
    ir: dict,
    superopt_res: dict,
    rattle_streams: dict[str, bytes],
    rattle_expr=None,
    enable_guards: bool = True,
) -> str:
    """Emit a self-contained Rust module exposing all ablation arms + const-generic entry points."""
    has_src = "src" in ir["order"]
    orig_expr = ir["expr"]
    best_expr = superopt_res["best"]
    orig_plan = sc.lower(orig_expr)
    best_plan = sc.lower(best_expr)
    guards = superopt_res.get("guards", []) if enable_guards else []
    r_expr = rattle_expr if rattle_expr is not None else best_expr

    # Optional k_one helper if discovered
    extra_helpers = []
    for g in guards:
        if g["name"] == "k_one" and g["effect"] == "read_modify_write":
            extra_helpers.append(
                _emit_compact_loop_fn("fast_k_one", g["expr"], sc.lower(g["expr"]), has_src, "")
            )

    guards_code = _emit_guard_shortcuts(guards, has_src) if enable_guards else ""

    parts = [
        "#![allow(dead_code, unused_variables, unused_parens, clippy::all)]",
        _cold_guard_fn(),
        f"""
#[inline(never)]
pub fn reference_orig(dst: &mut [u32], src: &[u32], k: u32) {{
    {_len_check(has_src)}
    for i in 0..dst.len() {{
        let d = dst[i];
        let s = {("src[i]" if has_src else "0u32")};
        dst[i] = {{ let dst = d; let src = s; {sc.scalar(orig_expr)} }};
    }}
}}

pub fn oracle(dst: u32, src: u32, k: u32) -> u32 {{
    ({sc.scalar(orig_expr, True)}) as u32
}}
""",
        *extra_helpers,
        _emit_compact_loop_fn("compact_unrewritten", orig_expr, orig_plan, has_src, ""),
        _emit_compact_loop_fn("compact_rewritten", best_expr, best_plan, has_src, ""),
        _emit_compact_loop_fn("compact_guarded", best_expr, best_plan, has_src, guards_code),
    ]

    for variant, stream in rattle_streams.items():
        parts.append(_emit_rattle_leaf(r_expr, variant, stream, has_src))

    parts.append(_emit_const_generic_entries(best_expr, best_plan, has_src, guards))
    return "\n".join(parts)

"""Lower a closed u32 expression tree to Rust scalar, AVX2 and AVX-512F kernels.

Only the known grammar below is printed. Names and tokens from a scanned file
never become code. One module is produced per loop.
"""

import hashlib
import json

MASK = (1 << 32) - 1
OPS = {
    "add": "add_epi32",
    "sub": "sub_epi32",
    "mul": "mullo_epi32",
    "xor": "xor_si256",
    "or": "or_si256",
    "and": "and_si256",
    "min": "min_epu32",
    "max": "max_epu32",
    "shl": "slli_epi32",
    "shr": "srli_epi32",
}
TYPES = {"dst": "&mut [u32]", "src": "&[u32]", "k": "u32"}
BINARY = {"xor": "^", "or": "|", "and": "&", "shl": "<<", "shr": ">>"}
CANDIDATES = ("avx2", "compact", "unroll4", "aligned", "avx512")
RATTLE_VARIANTS = ("rattle", "rattle_compact", "rattle_scheduled")
TINY_LIMIT = 16


def validate(ir):
    roles = ir["order"]
    if (
        "dst" not in roles
        or len(set(roles)) != len(roles)
        or not set(roles) <= TYPES.keys()
    ):
        raise ValueError("invalid argument roles")
    budget = 63

    def check(e, depth=0):
        nonlocal budget
        budget -= 1
        if budget < 0 or depth > 16:
            raise ValueError("expression budget exceeded")
        if type(e) is str and e in roles:
            return
        if type(e) is int and 0 <= e <= MASK:
            return
        if type(e) is not list or len(e) != 3 or type(e[0]) is not str:
            raise ValueError("invalid expression")
        op, a, b = e
        if op not in OPS and op not in ("sat_add", "sat_sub"):
            raise ValueError("unsupported operation")
        if op in ("shr", "shl") and (type(b) is not int or not 0 <= b < 32):
            raise ValueError("invalid shift")
        check(a, depth + 1)
        check(b, depth + 1)

    check(ir["expr"])


def lower(expr):
    """Use only lane-local operations. Duplicate the smaller subtree for saturation."""
    if not isinstance(expr, list):
        return expr
    op, x, y = expr
    a, b = lower(x), lower(y)
    if op == "sat_add":
        if len(str(a)) > len(str(b)):
            a, b = b, a
        # a + min(b, UINT32_MAX - a) never wraps.
        return ["add_epi32", a, ["min_epu32", b, ["xor_si256", a, MASK]]]
    if op == "sat_sub":
        if len(str(a)) < len(str(b)):
            return ["sub_epi32", a, ["min_epu32", a, b]]
        return ["sub_epi32", ["max_epu32", a, b], b]
    return [OPS[op], a, b]


def scalar(e, oracle=False):
    if type(e) is str:
        return e if not oracle else f"({e} as u64)"
    if type(e) is int:
        return str(e) + ("u64" if oracle else "u32")
    op, x, y = e
    a, b = scalar(x, oracle), scalar(y, oracle)
    if oracle:
        # Widen before arithmetic and reduce at every node. The input to
        # each operator fits u32, so intermediates fit u64.
        if op == "sat_add":
            return f"({a}+{b}).min(4294967295u64)"
        if op == "sat_sub":
            return f"{a}.saturating_sub({b})"
        if op == "sub":
            return f"(({a}+4294967296u64-{b}) & 4294967295u64)"
        if op in ("add", "mul", "shl"):
            sym = {"add": "+", "mul": "*", "shl": "<<"}[op]
            return f"(({a}{sym}{b}) & 4294967295u64)"
    if op in BINARY:
        return f"({a} {BINARY[op]} {b})"
    name = {
        "add": "wrapping_add",
        "sub": "wrapping_sub",
        "mul": "wrapping_mul",
        "sat_add": "saturating_add",
        "sat_sub": "saturating_sub",
    }.get(op, op)
    return f"({a}).{name}({b})"


def vector(plan, width, masked=False, *, accumulate=False):
    """Emit one vector in dependency order, computing repeated nodes once."""
    bits = 32 * width
    prefix = "_mm_" if bits == 128 else f"_mm{bits}_"
    lines = []
    seen = {}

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
            if accumulate:
                return "acc" if e == "dst" else "input"
            ptr = f"{e}.as_ptr().add(j).cast()"
            if masked:
                rhs = f"_mm512_maskz_loadu_epi32(mask, {ptr})"
            else:
                rhs = f"{prefix}loadu_si{bits}({ptr})"
        else:
            arg = "k" if e == "k" else f"{e}u32"
            rhs = f"{prefix}set1_epi32({arg} as i32)"
        name = f"v{len(seen)}"
        lines.append(f"let {name} = {rhs};")
        seen[key] = name
        return name

    result = emit(plan)
    if accumulate:
        return "\n".join([*lines, f"acc = {result};"])
    ptr = "dst.as_mut_ptr().add(j).cast()"
    if masked:
        lines.append(f"_mm512_mask_storeu_epi32({ptr}, mask, {result});")
    else:
        lines.append(f"{prefix}storeu_si{bits}({ptr}, {result});")
    return "\n".join(lines)


ARGS = "dst: &mut [u32], src: &[u32], k: u32"
CALL = "(dst, src, k)"


def wrapper(
    name, isa, body, guard, platform='target_arch = "x86_64"', *, inline="never"
):
    return f"""
#[allow(dead_code,unused_variables)]
#[inline({inline})]
fn {name}({ARGS}) {{
    {guard}
    #[cfg(all({platform}))]
    if std::is_x86_feature_detected!("{isa}") {{
        // SAFETY: feature checked, source and destination lengths established above.
        unsafe {{ {body} }}
        return;
    }}
    reference{CALL}
}}
"""


def implementation(name, plan, guard, source):
    wide = name == "avx512"
    width = 16 if wide else 8
    isa = "avx512f" if wide else "avx2"
    prefix = block = ""
    if name == "aligned":
        prefix = f"""
        let prefix=dst.as_ptr().align_offset(32).min(dst.len());
        while i<prefix {{
            dst[i]=lane(dst[i], {source}, k);
            i+=1;
        }}"""
    if name in ("unroll4", "aligned"):
        block = f"""
        while dst.len()-i>=32 {{
            for j in [i,i+8,i+16,i+24] {{
                {vector(plan, width)}
            }}
            i+=32;
        }}"""
    if wide:
        tail = f"""
        if i<dst.len() {{
            let mask=(1u16<<(dst.len()-i))-1;
            let j=i;
            {vector(plan, width, True)}
        }}"""
    elif name == "compact":
        tail = f"""
        if dst.len()-i>=4 {{
            let j=i;
            {vector(plan, 4)}
            i+=4;
        }}
        for offset in 0..3 {{
            if i+offset < dst.len() {{
                let i=i+offset;
                dst[i]=lane(dst[i], {source}, k);
            }}
        }}"""
    else:
        tail = f"""
        while i<dst.len() {{
            dst[i]=lane(dst[i], {source}, k);
            i+=1;
        }}"""
    return (
        wrapper(name, isa, f"body_{name}{CALL}", guard)
        + f"""
#[cfg(target_arch="x86_64")]
#[allow(dead_code,unused_variables)]
#[target_feature(enable="{isa}")]
unsafe fn body_{name}({ARGS}) {{
    use core::arch::x86_64::*;
    let mut i=0usize;
    // SAFETY: full blocks lie in both disjoint slices. Unaligned
    // accesses are allowed. Any masked tail activates only valid lanes.
    unsafe {{
        {prefix}
        {block}
        while dst.len()-i>={width} {{
            let j=i;
            {vector(plan, width)}
            i+={width};
        }}
        {tail}
    }}
}}
"""
    )


def symbol(expr, variant="rattle"):
    if variant not in RATTLE_VARIANTS:
        raise ValueError("unknown Rattle variant")
    # Keep the original name stable for existing modules and evidence.
    return (
        "bridge_synth_"
        + hashlib.sha256(json.dumps(expr, separators=(",", ":")).encode()).hexdigest()[
            :24
        ]
        + variant.removeprefix("rattle")
    )


def tiny_path():
    # A constant trip count lets LLVM unroll and combine independent lanes.
    # The equal-length guard must precede every store, even for one word.
    arms = "\n".join(
        f"{n} => {{ for i in 0..{n} {{ dst[i]=lane(dst[i], src[i], k); }} return; }}"
        for n in range(1, TINY_LIMIT)
    )
    return f"""
    // Safe Rust outside the assembly proof. No ISA dispatch on this path.
    match dst.len() {{
        0 => return,
        {arms}
        _ => {{}}
    }}
"""


def rattle(expr, code, guard, variant="rattle"):
    name = symbol(expr, variant)
    platform = 'target_arch="x86_64", target_os="linux", target_pointer_width="64"'
    body = f"{name}(dst.as_mut_ptr(), dst.len(), src.as_ptr(), src.len(), k);"
    rows = "\n".join(
        ".byte " + ",".join(map(str, code[i : i + 12])) for i in range(0, len(code), 12)
    )
    text = f"""
// Derived from Rattle's AddScaled.antt. Copyright 2026 Anthropic PBC.
// SPDX-License-Identifier: Apache-2.0
#[cfg(all({platform}))]
core::arch::global_asm!(r#"
.ifndef {name}
.section .text.{name},"ax",@progbits
.p2align 5
.globl {name}
.hidden {name}
.type {name},@function
{name}:
{rows}
.size {name},.-{name}
.previous
.endif
"#);
#[cfg(all({platform}))]
unsafe extern "C" {{
    fn {name}(d:*mut u32,n:usize,s:*const u32,m:usize,k:u32);
}}
""" + wrapper(variant, "avx2", body, guard, platform)
    if variant == "rattle_scheduled":
        text += wrapper(
            "hybrid", "avx2", body, guard + tiny_path(), platform, inline="always"
        )
    return text


def module(ir, plan, code=None, picks=None, cached=None, sizes=None):
    """Generate one independently usable Rust module. None selects a static policy."""
    validate(ir)
    roles = ir["order"]
    arguments = ", ".join(f"{p}: {TYPES[p]}" for p in roles)
    guard = "assert!(dst.len() == src.len());" if "src" in roles else ""
    source = "src[i]" if "src" in roles else "0"
    fallback_guard = "assert_eq!(dst.len(),src.len());" if "src" in roles else ""
    text = f"""// Generated by SIMD Bridge from an elementwise u32 expression.
// Review source equivalence and timing evidence before adoption.
#[allow(unused_variables,unused_parens)]
#[inline(always)]
fn lane(dst: u32,src:u32,k:u32)->u32 {{
    {scalar(ir["expr"])}
}}

#[allow(dead_code,unused_variables)]
#[inline(never)]
pub(crate) fn reference({ARGS}) {{
    {fallback_guard}
    for i in 0..dst.len() {{
        dst[i]=lane(dst[i], {source}, k);
    }}
}}
"""
    for name in CANDIDATES:
        text += implementation(name, plan, guard, source)
    # Also accept the original single-body API for archived callers.
    if isinstance(code, bytes):
        code = {"rattle": code}
    if code is None:
        code = {}
    if not isinstance(code, dict) or not code.keys() <= set(RATTLE_VARIANTS):
        raise ValueError("invalid Rattle assembly mapping")
    if code and "src" not in roles:
        raise ValueError("assembly requires two slices")
    for variant, stream in code.items():
        if not isinstance(stream, bytes) or not stream:
            raise ValueError("empty or invalid Rattle encoding")
        text += rattle(ir["expr"], stream, guard, variant)
    extra = ""
    if "src" not in roles:
        extra += "let src:&[u32]=&[];\n"
    if "k" not in roles:
        extra += "let k=0u32;\n"
    available = {*CANDIDATES, *code}
    if "rattle_scheduled" in code:
        available.add("hybrid")
        text += f"""
/// Inline Rust for fewer than {TINY_LIMIT} words. Longer slices use scheduled
/// assembly on supported CPUs or the Rust fallback. Lengths must be equal.
#[allow(dead_code,unused_variables)]
#[inline(always)]
pub fn apply_hybrid({arguments}) {{
    {extra}
    hybrid{CALL}
}}
"""
    if sizes is not None:
        import specialize

        available.update(specialize.candidates(code))
        text += specialize.emit(plan, guard, source, sizes, "rattle_scheduled" in code)
        text += f"""
/// A single-call alternative using the requested lengths and aligned stores.
#[allow(dead_code,unused_variables)]
#[inline(always)]
pub fn apply_specialized({arguments}) {{
    {extra}
    specialized{CALL}
}}
"""
    default = "reference"
    if picks is None:
        # Prefer the newest available assembly in the untuned static policy.
        default = next((v for v in reversed(RATTLE_VARIANTS) if v in code), "unroll4")
    keys = (
        "dst.len(),src.as_ptr().addr()%64,dst.as_ptr().addr()%64"
        if "src" in roles
        else "dst.len(),dst.as_ptr().addr()%64"
    )

    def policy(table, suffix):
        arms = []
        for (n, s, d), name in sorted((table or {}).items()):
            if name not in available:
                raise ValueError("invalid kernel")
            key = (n, s, d) if "src" in roles else (n, d)
            arms.append((key, name))
        if not arms:
            return default + suffix
        by_len = {}
        if sizes is not None and suffix:
            for key, name in arms:
                n = key[0]
                if n < specialize.MAX_WORDS and by_len.setdefault(n, name) != name:
                    raise ValueError("conflicting choices for one length")
            arms = [(key, name) for key, name in arms if key[0] >= specialize.MAX_WORDS]
        result = default + suffix
        if arms:
            cases = "".join(f"{key}=>{name}{suffix},\n" for key, name in arms)
            result = f"match ({keys}) {{{cases}_=>{result},}}"
        if by_len:
            cases = "".join(f"{n}=>{name}{suffix},\n" for n, name in by_len.items())
            result = f"match dst.len() {{{cases}_=>{result},}}"
        return result

    body = policy(picks, CALL)
    shape = "dst:&[u32]" + (", src:&[u32]" if "src" in roles else "")
    select_args = "dst,src" if "src" in roles else "dst,&[]"
    types = ", ".join(TYPES[p] for p in roles)
    params = ", ".join(roles)
    # A one-word fallback is cheaper than looking up the layout, calling
    # the generic slice loop and paying its vector-length checks. Preserve
    # any tuned choice for that length and the equal-length panic.
    if picks is not None and all(n != 1 for n, _, _ in picks):
        word = "src[0]" if "src" in roles else "0"
        if sizes is not None:
            body = specialize.singleton(guard, word) + body
        else:
            body = f"""
        if dst.len() == 1 {{
            {guard}
            dst[0] = lane(dst[0], {word}, k);
            return;
        }}
        {body}"""
    return (
        text
        + f"""
#[allow(dead_code,unused_variables)]
fn choose(dst:&[u32],src:&[u32]) -> fn(&mut [u32], &[u32], u32) {{
    {policy(cached, "")}
}}

/// Choose once for repeated calls with this layout. Each call still checks
/// lengths and CPU features. The returned function does not borrow the slices.
#[allow(dead_code,unused_variables)]
pub fn select({shape}) -> impl Fn({types}) + use<> {{
    let kernel = choose({select_args});
    move |{params}| {{
        {extra}
        kernel{CALL}
    }}
}}

/// Apply this transform. Any two slices must have the same length.
#[allow(unused_variables)]
#[inline(always)]
pub fn apply({arguments}) {{
    {extra}
    {body}
}}
"""
    )

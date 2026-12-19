"""Workload-specific, bounded code generation and length-only policy selection."""

from collections import defaultdict
from statistics import median

import optimize
from synth_codegen import ARGS, CALL, TINY_LIMIT, vector

MAX_WORDS = 512
MAX_LENGTHS = 64


def lengths(cases):
    """The short switch is always present. Bound the extra code for dense sweeps."""
    return sorted({n for n, _, _ in cases if TINY_LIMIT <= n < MAX_WORDS})[:MAX_LENGTHS]


def pooled(cases, scores, pairs, choices=None):
    """Pool short calls by length. Tune long calls individually by layout.

    A cached selection still uses the exact layout at every size. Validation
    tests only the frozen arm. The win test remains per case for all sizes.
    """
    groups = defaultdict(list)
    for key in cases:
        if key[0]:
            groups[key[0] if key[0] < MAX_WORDS else key].append(key)
    picks = {}
    for keys in groups.values():
        # A short arm must pass both criteria on a strict majority of layouts.
        def score(name):
            values = [scores[key, name] for key in keys]
            threshold = 1.05 if choices else 1.10
            qualified = sum(optimize.passes(v, pairs, threshold) for v in values)
            return (qualified > len(keys) // 2, median(r for r, _ in values))

        best = max(choices, key=score) if choices else "dispatch"
        if score(best)[0]:
            for key in keys:
                picks[key] = best if choices else cases[key]
    return picks


def candidates(variants):
    return ["specialized"] + (["peeled"] if "rattle_scheduled" in variants else [])


def singleton(guard, word):
    # Test the source first. A switch on destination length would otherwise
    # route a single update through a large indirect jump table too.
    check = "src.len()" if guard else "dst.len()"
    return f"""
    if {check} == 1 {{
        {guard}
        dst[0] = lane(dst[0], {word}, k);
        return;
    }}"""


def emit(plan, guard, source, sizes, scheduled):
    if sizes != lengths((n, 0, 0) for n in sizes if type(n) is int):
        raise ValueError("invalid specialization lengths")
    word = "src[0]" if guard else "0"
    # Give LLVM a separate, constant-trip-count arm for each short update.
    small = "".join(
        f"{n} => {{ for i in 0..{n} {{ dst[i]=lane(dst[i],{source},k); }} }},\n"
        for n in range(2, TINY_LIMIT)
        if n != 8
    )
    fixed = "".join(f"{n} => fixed::<{n}>{CALL},\n" for n in sizes)
    result = f"""
#[allow(dead_code,unused_variables)]
#[inline(always)]
fn specialized({ARGS}) {{
    {singleton(guard, word)}
    {guard}
    #[cfg(target_arch="x86_64")]
    if std::is_x86_feature_detected!("avx2") {{
        // SAFETY: the length test covers both disjoint 4-word accesses.
        unsafe {{
            if dst.len() == 8 {{
                use core::arch::x86_64::*;
                for j in [0, 4] {{
                    {vector(plan, 4)}
                }}
            }} else {{
                match dst.len() {{
                    0 => (),
                    {small}
                    {fixed}
                    n if n >= {MAX_WORDS} => aligned{CALL},
                    _ => compact{CALL},
                }}
            }}
        }}
        return;
    }}
    reference{CALL}
}}

#[allow(dead_code,unused_variables)]
#[cfg(target_arch="x86_64")]
#[target_feature(enable="avx2")]
#[inline]
unsafe fn fixed<const N:usize>({ARGS}) {{
    // Only reached from an AVX2 context. Re-establish slice bounds here.
    assert!(dst.len() == N);
    {guard}
    use core::arch::x86_64::*;
    let mut j=0;
    // SAFETY: each iteration reads and writes exactly one complete vector.
    unsafe {{
        while j + 8 <= N {{
            {vector(plan, 8)}
            j+=8;
        }}
    }}
    for i in j..N {{ dst[i]=lane(dst[i],{source},k); }}
}}
"""
    if scheduled:
        result += f"""
#[allow(dead_code,unused_variables)]
#[inline(never)]
fn peeled({ARGS}) {{
    {guard}
    let skip = if dst.len() >= {MAX_WORDS} {{
        dst.as_ptr().align_offset(32).min(dst.len())
    }} else {{0}};
    // Rust owns the alignment prefix. The assembly proof covers the suffix.
    for i in 0..skip {{dst[i] = lane(dst[i],src[i],k);}}
    rattle_scheduled(&mut dst[skip..], &src[skip..], k);
}}
"""
    return result

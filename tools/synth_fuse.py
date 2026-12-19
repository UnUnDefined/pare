"""Combine four updates with the same immutable source and no intermediate reads."""

from pathlib import Path

import synth_codegen as gen
import synth_smt as smt

# Search for a binary parameter operation. A universal two-step identity
# composes three times. No associativity of the chosen operation is assumed.
REDUCERS = ("add", "mul", "or", "and", "xor", "min", "max", "first", "last")


def combine(op, a, b):
    if op == "first":
        return a
    if op == "last":
        return b
    return [op, a, b]


def term(z, expr, dst, src, k):
    return smt._term(z, expr, dict(dst=dst, src=src, k=k), smt._scalar)


PREFIX = "saturating_prefix"
FACTORED = "factored_shift"


def factor_shift(expr):
    """Find F(d,s,k) = (d << h) + C * g(s,k) with no d in g."""

    def independent(e):
        if isinstance(e, list):
            return independent(e[1]) and independent(e[2])
        return e != "dst"

    if not isinstance(expr, list) or expr[0] != "add":
        return None
    for shifted, product in [expr[1:], expr[:0:-1]]:
        if not (
            isinstance(shifted, list)
            and shifted[:2] == ["shl", "dst"]
            and isinstance(product, list)
            and product[0] == "mul"
        ):
            continue
        for g, c in [product[1:], product[:0:-1]]:
            if type(c) is int and independent(g):
                return shifted[2], c, g
    return None


def factored_tree(h, c, terms):
    # The multipliers are reduced modulo 2^32, even at h >= 8.
    def scaled(word, n):
        return ["mul", word, (1 << (n * h)) & gen.MASK]

    a, b, x, y = terms
    left = ["add", scaled(a, 3), scaled(b, 2)]
    right = ["add", scaled(x, 1), y]
    return ["add", scaled("dst", 4), ["mul", ["add", left, right], c]]


def factored_failure(z, h, c):
    # Treat g(s, k_i) as arbitrary words. Prove the shift conversion
    # separately so polynomial normalization sees only sums and products.
    dst = z.BitVec("dst", 32)
    words = z.BitVecs("g0 g1 g2 g3", 32)
    inputs = {str(w): w for w in [dst, *words]}
    expected = dst
    for word in words:
        expected = expected * (1 << h) + c * word
    tree = factored_tree(h, c, list(map(str, words)))
    actual = smt._term(z, tree, inputs, smt._scalar)
    return z.Or((dst << h) != dst * (1 << h), expected != actual)


def factored_body(expr):
    h, c, g = factor_shift(expr)

    def subst(e, i):
        if isinstance(e, list):
            return [e[0], subst(e[1], i), subst(e[2], i)]
        return f"keys[{i}]" if e == "k" else e

    tree = factored_tree(h, c, [subst(g, i) for i in range(4)])
    lane = gen.scalar(tree)
    arms = "".join(
        f"{n} => {{for i in 0..{n} {{dst[i]=update(dst[i],src[i]);}}}},\n"
        for n in range(1, gen.TINY_LIMIT)
    )
    return f"""
    let update=|dst:u32,src:u32| {{ {lane} }};
    match dst.len() {{
        {arms}
        _=>for (d,&s) in dst.iter_mut().zip(src) {{ *d=update(*d,s); }},
    }}
    """


def proof_query(z, failure, out):
    # Normalize polynomial arithmetic modulo 2^32 before bit-blasting.
    solver = z.Then(z.With("simplify", som=True), "qfbv").solver()
    solver.set(timeout=5000)
    solver.add(failure)
    query = (
        "(set-logic QF_BV)\n"
        + solver.sexpr()
        + "(check-sat-using (then (using-params simplify :som true) qfbv))\n"
    )
    if solver.check() != z.unsat:
        return False
    (out / "reduce.smt2").write_text(query)
    return True


def prefix_failure(z):
    """Prove distributivity and the unsigned no-carry test separately.

    Every low product is a word. The result is MAX if any addition carried,
    including the final addition of the previous destination. Independent
    word variables avoid bit-blasting the products in the second claim.
    """
    s = z.BitVec("s", 32)
    keys = z.BitVecs("k0 k1 k2 k3", 32)
    failures = [s * sum(keys[:i]) != sum(s * k for k in keys[:i]) for i in range(1, 5)]
    # Associativity and commutativity allow moving the old destination
    # from the start of the saturating sum to the end. Prove one mask
    # transition for any word, regardless of earlier carries.
    x, y, t = z.BitVecs("x y t", 32)
    ok = z.Bool("no_previous_carry")

    def sat(a, b):
        return smt._scalar(z, "sat_add", a, b)

    failures.extend(
        [
            sat(x, y) != sat(y, x),
            sat(x, sat(y, t)) != sat(sat(x, y), t),
            sat(z.If(ok, x, gen.MASK), y)
            != z.If(z.And(ok, z.UGE(x + y, x)), x + y, gen.MASK),
        ]
    )
    return z.Or(*failures)


def reduction(expr, out: Path, factor=False):
    """A failed or inconclusive search always leaves all four operations intact."""
    import z3 as z

    if factor and (found := factor_shift(expr)):
        h, c, _ = found
        if proof_query(z, factored_failure(z, h, c), out):
            return FACTORED

    products = (["mul", "k", "src"], ["mul", "src", "k"])
    if any(
        expr in (["sat_add", "dst", product], ["sat_add", product, "dst"])
        for product in products
    ):
        return PREFIX if proof_query(z, prefix_failure(z), out) else None

    d, s, a, b = z.BitVecs("dst src a b", 32)
    expected = term(z, expr, term(z, expr, d, s, a), s, b)
    for name in REDUCERS:
        key = smt._term(z, combine(name, "a", "b"), {"a": a, "b": b}, smt._scalar)
        failure = expected != term(z, expr, d, s, key)

        # Quickly eliminate bad candidates using concrete inputs. Passing
        # these examples is never sufficient to select a reduction.
        def example(values):
            return z.simplify(
                z.substitute(
                    failure,
                    *[
                        (var, z.BitVecVal(n, 32))
                        for var, n in zip((d, s, a, b), values)
                    ],
                )
            )

        if any(
            z.is_true(example(inputs))
            for inputs in [
                (1, 3, 5, 8),
                (20, 7, 3, 9),
                (0, 97, 31, 3),
                (0, 0x80000000, 1, 3),
                (0xFFFFFFFF, 0xAABBCCDD, 0x12110F, 0x734411),
                (4, 17, 9, 1),
            ]
        ):
            continue
        if proof_query(z, failure, out):
            return name
    return None


ARGS = "dst:&mut [u32], src:&[u32], keys:[u32;4]"


def emit(plan, reducer, expr=None):
    if reducer == FACTORED:
        body = factored_body(expr)
        extra = ""
    elif reducer and reducer != PREFIX:
        if reducer not in REDUCERS:
            raise ValueError("unknown reducer")
        key = "keys[0]"
        for i in range(1, 4):
            key = combine(reducer, key, f"keys[{i}]")
        body = f"""
        let k = {gen.scalar(key)};
        hybrid(dst,src,k);
"""
        extra = ""
    else:
        body = """
        #[cfg(target_arch="x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: the slices have equal length and AVX2 is available.
            unsafe { four_vectors(dst,src,keys) }
            return;
        }
        four_scalar(dst,src,keys);
"""
        extra = f"""
#[cfg(target_arch="x86_64")]
#[target_feature(enable="avx2")]
unsafe fn four_vectors({ARGS}) {{
    use core::arch::x86_64::*;
    let mut j=0;
    // SAFETY: complete eight-word vectors, then disjoint single lanes.
    unsafe {{
        while dst.len()-j >= 8 {{
            let ptr=dst.as_mut_ptr().add(j);
            let input=_mm256_loadu_si256(src.as_ptr().add(j).cast());
            let mut acc=_mm256_loadu_si256(ptr.cast());
            for k in keys {{
                {gen.vector(plan, 8, accumulate=True)}
            }}
            _mm256_storeu_si256(ptr.cast(),acc);
            j+=8;
        }}
    }}
    for i in j..dst.len() {{
        let mut v=dst[i];
        for k in keys {{v=lane(v,src[i],k);}}
        dst[i]=v;
    }}
}}
"""
        if reducer == PREFIX:
            body = (
                """
            #[cfg(target_arch="x86_64")]
            if dst.len()>=16 && std::is_x86_feature_detected!("avx512f") {
                // SAFETY: equal slices, feature checked, masked carries are lane-local.
                unsafe {prefix_vectors(dst,src,keys);}
                return;
            }
            """
                + body
            )
            extra += f"""
#[cfg(target_arch="x86_64")]
#[target_feature(enable="avx512f")]
unsafe fn prefix_vectors({ARGS}) {{
    use core::arch::x86_64::*;
    let [a,b,c,d]=keys;
    let b=a.wrapping_add(b);
    let c=b.wrapping_add(c);
    let d=c.wrapping_add(d);
    let mut i=0;
    // SAFETY: full blocks contain 16 elements of each slice. The final
    // mask enables only the low 1..15 valid lanes for both loads and store.
    unsafe {{
        let update=|prior:__m512i,input:__m512i| {{
            let p0=_mm512_mullo_epi32(input,_mm512_set1_epi32(a as i32));
            let p1=_mm512_mullo_epi32(input,_mm512_set1_epi32(b as i32));
            let p2=_mm512_mullo_epi32(input,_mm512_set1_epi32(c as i32));
            let p3=_mm512_mullo_epi32(input,_mm512_set1_epi32(d as i32));
            let sum=_mm512_add_epi32(p3,prior);
            let ok=_mm512_cmpge_epu32_mask(p1,p0);
            let ok=_mm512_mask_cmpge_epu32_mask(ok,p2,p1);
            let ok=_mm512_mask_cmpge_epu32_mask(ok,p3,p2);
            let ok=_mm512_mask_cmpge_epu32_mask(ok,sum,p3);
            _mm512_mask_mov_epi32(_mm512_set1_epi32(-1),ok,sum)
        }};
        while dst.len()-i>=16 {{
            let ptr=dst.as_mut_ptr().add(i);
            let prior=_mm512_loadu_si512(ptr.cast());
            let input=_mm512_loadu_si512(src.as_ptr().add(i).cast());
            _mm512_storeu_si512(ptr.cast(),update(prior,input));
            i+=16;
        }}
        if i<dst.len() {{
            let valid=(1u16<<(dst.len()-i))-1;
            let ptr=dst.as_mut_ptr().add(i);
            let prior=_mm512_maskz_loadu_epi32(valid,ptr.cast());
            let input=_mm512_maskz_loadu_epi32(valid,src.as_ptr().add(i).cast());
            _mm512_mask_storeu_epi32(ptr.cast(),valid,update(prior,input));
        }}
    }}
}}
"""
    return f"""
/// Apply four keys in order. The source is constant and only the final
/// destination is observable. Check lengths before any mutation.
#[inline]
pub fn apply_four({ARGS}) {{
    assert!(dst.len()==src.len());
    {body}
}}

#[allow(dead_code)]
#[inline(never)]
fn four_scalar({ARGS}) {{
    assert!(dst.len()==src.len());
    for (d,&s) in dst.iter_mut().zip(src) {{
        let mut v=*d;
        for k in keys {{v=lane(v,s,k);}}
        *d=v;
    }}
}}
{extra}
"""

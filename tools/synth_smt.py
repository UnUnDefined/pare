"""Check u32 expression lowering and a generic vector/tail partition with Z3.

These queries compare two IR trees, assuming independent lanes and valid,
disjoint, equal-length slices. They do not inspect Rust, the emitted intrinsic
calls, instruction selection, machine code, actual pointers or memory state.
"""

from hashlib import sha256
from pathlib import Path

_MAX = (1 << 32) - 1
_TIMEOUT_MS = 10_000


def _scalar(z, op, a, b):
    """Source semantics. Multiplication, subtraction and addition wrap."""
    match op:
        case "add":
            return a + b
        case "sub":
            return a - b
        case "mul":
            return a * b
        case "xor":
            return a ^ b
        case "and":
            return a & b
        case "or":
            return a | b
        case "min":
            return z.If(z.ULE(a, b), a, b)
        case "max":
            return z.If(z.UGE(a, b), a, b)
        case "shl":
            return a << b
        case "shr":
            return z.LShR(a, b)
        case "sat_add":
            # Compare against the untruncated, 33-bit mathematical sum.
            total = z.ZeroExt(1, a) + z.ZeroExt(1, b)
            return z.If(z.UGT(total, _MAX), _MAX, z.Extract(31, 0, total))
        case "sat_sub":
            return z.If(z.ULT(a, b), 0, a - b)
        case _:
            raise ValueError(f"unknown scalar operation {op!r}")


def _intrinsic(z, op, a, b):
    """One 32-bit lane of the named integer intrinsic."""
    match op:
        case "add_epi32":
            return a + b
        case "sub_epi32":
            return a - b
        case "mullo_epi32":
            return a * b
        case "xor_si256" | "xor_si512":
            return a ^ b
        case "and_si256" | "and_si512":
            return a & b
        case "or_si256" | "or_si512":
            return a | b
        case "min_epu32":
            return z.If(z.ULT(a, b), a, b)
        case "max_epu32":
            return z.If(z.UGT(a, b), a, b)
        case "slli_epi32":
            return a << b
        case "srli_epi32":
            return z.LShR(a, b)
        case _:
            raise ValueError(f"unknown vector operation {op!r}")


def _term(z, tree, inputs, semantics):
    if isinstance(tree, str) and tree in inputs:
        return inputs[tree]
    if type(tree) is int and 0 <= tree <= _MAX:
        return z.BitVecVal(tree, 32)
    if not isinstance(tree, list) or len(tree) != 3 or not isinstance(tree[0], str):
        raise ValueError("expected binary operation, dst, src, k or u32 constant")
    op, left, right = tree
    if op in ("shl", "shr") and not (type(right) is int and 0 <= right < 32):
        raise ValueError("source shift needs a constant in 0..31")
    if op in ("slli_epi32", "srli_epi32") and not (
        type(right) is int and 0 <= right <= 255
    ):
        raise ValueError("vector shift needs an immediate u8")
    a = _term(z, left, inputs, semantics)
    b = _term(z, right, inputs, semantics)
    return semantics(z, op, a, b)


def _bounds_failure(z, width):
    """Can any step, block, prefix or tail violate the slice partition?"""
    n, i, lane, j = z.BitVecs("n i lane j", 64)
    mask = width - 1
    # Valid Rust [u32] slices span at most isize::MAX bytes. A step can start
    # at any i in [0,n], including after a prefix or a wider vector loop.
    limits = z.And(z.ULE(n, ((1 << 63) - 1) // 4), z.ULE(i, n), z.ULT(lane, width))
    full = z.UGE(n - i, width)
    step = z.And(
        z.UGT(i + width, i),
        z.Implies(full, z.ULE(i + width, n)),
        z.Implies(full, z.And(z.UGE(i + lane, i), z.ULT(i + lane, n))),
        z.Implies(z.ULT(i, n), z.And(z.UGT(i + 1, i), z.ULE(i + 1, n))),
    )
    # Partition the slice (or remaining subslice) into full blocks then a
    # tail of length < width. Each valid j has a unique block and lane.
    end = n & ~mask
    block = j & ~mask
    partition = z.And(
        z.ULE(end, n),
        z.ULT(n - end, width),
        z.Implies(
            z.ULT(j, n),
            z.And(
                z.Xor(z.ULE(block + width, n), z.UGE(j, end)),
                block + (j & mask) == j,
                z.ULT(j & mask, width),
            ),
        ),
    )
    properties = [step, partition]
    if width == 4:
        # Compact cleanup runs up to three one-word steps after the four-wide tail.
        rest = n - i
        properties.append(
            z.Implies(
                z.ULT(rest, 4),
                z.And(
                    z.ULT(rest, 4),
                    z.UGE(i + 2, i),
                    z.Implies(z.ULT(lane, 3), z.ULT(lane, rest) == z.ULT(i + lane, n)),
                ),
            )
        )
    if width == 8:
        # Peel at most seven words from a u32-aligned destination. The
        # prefix can exhaust the slice, otherwise the next word is aligned.
        offset = z.BitVec("dst_word_offset", 64) & 7
        distance = (-offset) & 7
        prefix = z.If(z.ULT(n, distance), n, distance)
        properties += [
            z.ULE(prefix, 7),
            z.ULE(prefix, n),
            z.Or(prefix == n, ((prefix + offset) & 7) == 0),
            z.Implies(z.ULT(j, prefix), z.ULT(j, n)),
            prefix + (n - prefix) == n,
        ]
    if width == 16:
        # Masked cleanup activates exactly the remaining lanes, including
        # a zero mask when the preceding full blocks exhausted the slice.
        active = (1 << z.Extract(15, 0, n - i)) - 1
        enabled = (active & (1 << z.Extract(15, 0, lane))) != 0
        properties.append(z.Implies(z.Not(full), enabled == z.ULT(i + lane, n)))
    if width == 32:
        # Four disjoint 8-lane groups cover the unrolled iteration.
        group = lane & ~7
        properties += [
            z.Or(*(group == offset for offset in (0, 8, 16, 24))),
            group + (lane & 7) == lane,
        ]
    return z.And(limits, z.Not(z.And(*properties)))


def _check(z, failure, path):
    solver = z.SolverFor("QF_BV")
    solver.set(timeout=_TIMEOUT_MS)
    solver.add(failure)
    query = f"(set-logic QF_BV)\n{solver.sexpr()}(check-sat)\n".encode()
    path.write_bytes(query)
    result = solver.check()
    if result == z.sat:
        raise ValueError(f"{path.name} counterexample: {solver.model()}")
    if result != z.unsat:
        raise ValueError(f"{path.name} unknown: {solver.reason_unknown()}")
    return {"file": path.name, "status": "unsat", "sha256": sha256(query).hexdigest()}


def prove(expr, plan, out: Path) -> dict:
    """Write replayable negated obligations. Only unsat results pass."""
    try:
        import z3 as z
    except ImportError as exc:
        raise ValueError("SMT checks require the optional z3-solver package") from exc

    inputs = {name: z.BitVec(name, 32) for name in ("dst", "src", "k")}
    source = _term(z, expr, inputs, _scalar)
    vector = _term(z, plan, inputs, _intrinsic)
    checks = [_check(z, source != vector, out / "lane.smt2")]
    for width in (4, 8, 16, 32):
        checks.append(
            _check(z, _bounds_failure(z, width), out / f"bounds-{width}.smt2")
        )
    return {
        "solver": "Z3",
        "version": z.get_version_string(),
        "scope": "u32 lane IR equivalence and generic 64-bit slice index partition only",
        "obligations": checks,
    }

"""Finds pieces of an expression graph that one x86-64 instruction computes.

A piece is a node (the root) and up to a few inner nodes (the leaves) that cut it off from everything
else. It is run on chosen integers, the constants of an instruction (mask, matrix, table, factor) are read
off its answers, and `laws.Cover` goes to the gate, which proves the piece equal to the instruction's
definition in isa.py for every input. Works the same in loops and in functions without loops.

Only pieces of at least MIN_OPS operations count, or with a load from a constant table: below that LLVM's
own instruction selection does the work. `isa.NATIVE` marks instructions LLVM also finds in larger patterns.
"""
import functools
import os
import random
import time

from . import isa, laws, solvers
from .fingerprint import Program, _crc32c, interesting
from .hacks import Candidate, RegionHack
from .verify import mask

MIN_OPS = 4
MAX_OPS = 150  # of 3,008 pieces ever proved 4 were larger, and there are thousands of ways to cut a large region
FREE = ("zext", "sext", "trunc", "freeze")
CUTS = 8  # alternatives kept per node


@functools.lru_cache(None)
def inputs(widths):
    """What a piece with leaves of these widths is run on."""
    if len(widths) == 1 and widths[0] <= 8:
        return [(v,) for v in range(1 << widths[0])]
    rng = random.Random(4)
    out = [tuple(interesting(rng, w, j) for w in widths) for j in range(10)] + [tuple(interesting(rng, w, 10) for w in widths) for _ in range(30)]
    for _ in range(8):  # equal and nearly equal inputs decide between look-alikes
        v = rng.getrandbits(64) >> rng.choice((0, 32, 56))
        out.append(tuple(v + rng.choice((0, 0, 1, -1)) & mask(w) for w in widths))
    return out


class Piece:
    """The function a cone computes, on integers."""

    def __init__(self, contract, root, leaves):
        self.root, self.leaves, self.nodes = root, tuple(leaves), contract["body"]["nodes"]
        self.widths, self.w = [self.nodes[i]["w"] for i in leaves], self.nodes[root]["w"]
        self.program = Program(contract, [root], given=leaves)
        order = [("node", i) for i in leaves]
        self.ok = all((kind, x) in order for kind, x, _ in self.program.atoms)  # a floating-point result is an atom too, and never a leaf
        self.place = [order.index((kind, x)) for kind, x, _ in self.program.atoms] if self.ok else []
        self.tried = inputs(tuple(self.widths))
        self.got = self.run(self.tried) if self.ok else []

    def run(self, rows):
        return [out[0] for out in self.program.run([tuple(r[k] for k in self.place) for r in rows])]

    def is_(self, f):
        return self.ok and all(f(*x) & mask(self.w) == y for x, y in zip(self.tried, self.got))  # no answers fit nothing, and not everything


# -- one input -----------------------------------------------------------------------------------

def _linear(p):
    """(columns, constant) if the piece is affine over GF(2) in its one input."""
    n = p.widths[0]
    zero, *cols = p.run([(0,), *((1 << j,) for j in range(n))])
    cols = [c ^ zero for c in cols]
    for (x,), y in zip(p.tried, p.got):
        for j in range(n):
            if x >> j & 1:
                y ^= cols[j]
        if y != zero:
            return None
    return cols, zero


def one_input(p):
    n, w = p.widths[0], p.w
    if len(set(p.got)) == 1:
        return
    if p.is_(lambda x: x.bit_count()):
        yield "popcnt", {}
    if n in (8, 16, 32, 64):
        if p.is_(lambda x: (x & -x).bit_length() - 1 if x else n):
            yield "tzcnt", {}
        if p.is_(lambda x: n - x.bit_length()):
            yield "lzcnt", {}
        for name, f in (("blsi", lambda x: x & -x), ("blsr", lambda x: x & x - 1), ("blsmsk", lambda x: x ^ (x - 1 & mask(n)))):
            if p.is_(lambda x, f=f: f(x) & mask(n)):
                yield name, {}
        if w == n and p.is_(lambda x: -x if x >> n - 1 else x):
            yield "abs", {}
    lin = _linear(p) if n <= 128 else None
    if lin:
        yield from _by_matrix(p, *lin)
    if n <= 8:
        yield from _by_table(p)
    elif w == 1:
        yield from _by_set(p)
    if n % 8 == 0 and n >= 16:
        yield from _bytes_of(p)


def _by_matrix(p, cols, zero):
    n, w = p.widths[0], p.w
    if not zero:
        if n in (16, 32, 64) and n % 16 == 0 and w == n and p.is_(lambda x: int.from_bytes(x.to_bytes(n // 8, "little"), "big")):
            yield "bswap", {}
            return
        if w == n and n in (8, 16, 32, 64):
            for k in range(1, n):
                if cols[0] == 1 << k and all(c == 1 << (j + k) % n for j, c in enumerate(cols)):
                    yield "rol", {"count": k}
                    return
        used = [j for j, c in enumerate(cols) if c]
        single = all(not cols[j] & cols[j] - 1 for j in used)
        out = [cols[j] for j in used]
        if single and used and n <= 64:
            if out == [1 << k for k in range(len(used))]:
                if used == list(range(used[0], used[0] + len(used))):
                    yield "bextr", {"start": used[0], "length": len(used)}
                else:
                    yield "pext", {"mask": sum(1 << j for j in used)}
                return
            if used == list(range(len(used))) and out == sorted(out) and w <= 64 and len(used) > 1:
                yield "pdep", {"mask": sum(out)}
                return
        if n <= 64 and cols[0].bit_count() > 1 and all(c == cols[0] << j & mask(w) for j, c in enumerate(cols)):
            yield "pclmulqdq", {"by": cols[0]}
        # A factor with bits that only show up higher: read it off all columns.
        if n <= 64 and w > n and all(c == cols[0] << j & mask(w) for j, c in enumerate(cols)) and cols[0].bit_count() > 1:
            return
    if n % 8 == 0 and w == n:  # the same 8 by 8 matrix on every byte
        first = [c & 255 for c in cols[:8]]
        if all(cols[8 * b + j] == first[j] << 8 * b for b in range(n // 8) for j in range(8)) and zero == int.from_bytes(bytes([zero & 255]) * (n // 8), "little"):
            rows = [sum((first[j] >> i & 1) << j for j in range(8)) for i in range(8)]
            if any(r & r - 1 for r in rows) or rows != [1 << i for i in range(8)]:
                yield "gf2p8affineqb", {"matrix": rows, "constant": zero & 255}


_BICLIQUE_TIMEOUT_MS = 2000
_BICLIQUE_CACHE = {}  # 256-bit charset bitmask -> (tuple[int, ...], tuple[int, ...]) or None


def _sat_biclique_mode():
    """Configured SAT biclique byte-class synthesis mode: 'auto' (default), '1', or '0'."""
    raw = (os.environ.get("EVIS_SAT_BICLIQUE") or "auto").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return "0"
    if raw in ("1", "on", "true", "yes"):
        return "1"
    return "auto"


def _sat_biclique_enabled():
    return _sat_biclique_mode() != "0"


def close_biclique_solver():
    """Close and reap the persistent `pare-bv-sat` worker bridge if active."""
    solvers._l1_lee_close()


def _bv8_hex(val):
    return f"#x{val & 0xFF:02x}"


def _parse_bv_int(val):
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        s = val.strip()
        if s.startswith(("0x", "0X")):
            return int(s, 16)
        if s.startswith("#x"):
            return int(s[2:], 16)
        if s.startswith("#b"):
            return int(s[2:], 2)
        if s.isdigit():
            return int(s)
    return None


def _strip_check_sat(smt2):
    text = smt2.rstrip()
    if text.endswith("(check-sat)"):
        text = text[:-len("(check-sat)")].rstrip()
    return text + "\n"


def _mux16_smt(table, idx4):
    """Balanced 4-bit mux tree for table[idx4] (BV8)."""
    def rec(vals, bit):
        if len(vals) == 1 or len(set(vals)) == 1:
            return _bv8_hex(vals[0])
        half = len(vals) // 2
        return f"(ite (= ((_ extract {bit} {bit}) {idx4}) #b1) {rec(vals[half:], bit - 1)} {rec(vals[:half], bit - 1)})"
    return rec(table, 3)


def _solve_lee_qfbv(smt2, timeout_ms=_BICLIQUE_TIMEOUT_MS, want_model=False):
    binary = solvers._lee_binary()
    if not binary:
        return "unavailable", {}
    with solvers._L1_LEE_LOCK:
        ans, raw_model, _, _ = solvers._L1_LEE.ask(binary, smt2, timeout_ms, want_model=want_model)
    if ans != "sat" or not want_model or not isinstance(raw_model, dict):
        return ans, {}
    model = {}
    for k, v in raw_model.items():
        parsed = _parse_bv_int(v)
        if parsed is not None:
            model[k.strip("|")] = parsed
    return ans, model


def _solve_bitwuzla_qfbv(smt2_body, timeout_ms=_BICLIQUE_TIMEOUT_MS, want_model=False):
    import bitwuzla
    opts = bitwuzla.Options()
    opts.set(bitwuzla.Option.TIME_LIMIT_PER, max(1, int(timeout_ms)))
    if want_model:
        opts.set(bitwuzla.Option.PRODUCE_MODELS, True)
    tm = bitwuzla.TermManager()
    parser = bitwuzla.Parser(tm, opts, "smt2")
    deadline = time.monotonic() + max(1, int(timeout_ms)) / 1000.0
    timed_out = False

    def over():
        nonlocal timed_out
        if time.monotonic() > deadline:
            timed_out = True
        return timed_out

    parser.configure_terminator(over)
    try:
        parser.parse(smt2_body, True, False)
    except Exception:
        return "unknown", {}
    if timed_out:
        return "unknown", {}
    parser.configure_terminator(lambda: False)
    s = parser.bitwuzla()
    res = s.check_sat()
    status = {bitwuzla.Result.SAT: "sat", bitwuzla.Result.UNSAT: "unsat"}.get(res, "unknown")
    model = {}
    if status == "sat" and want_model:
        for t in parser.get_declared_funs():
            sort = t.sort()
            sym = t.symbol().strip("|")
            if sort.is_bv():
                model[sym] = int(s.get_value(t).value(10))
            elif sort.is_bool():
                model[sym] = 1 if s.get_value(t).value() else 0
    return status, model


def _solve_z3_qfbv(smt2, timeout_ms=_BICLIQUE_TIMEOUT_MS):
    import z3
    ctx = z3.Context()
    s = z3.SolverFor("QF_BV", ctx=ctx)
    s.set(timeout=max(1, int(timeout_ms)))
    try:
        s.from_string(smt2)
    except z3.Z3Exception:
        return "unknown"
    res = str(s.check())
    return res if res in ("sat", "unsat") else "unknown"


def _biclique_structure(bitmask):
    """Deduplicated non-empty row/column representatives and a fooling set lower bound on boolean rank."""
    row_sigs = [(bitmask >> (r << 4)) & 0xFFFF for r in range(16)]
    col_sigs = [sum(((bitmask >> ((r << 4) | c)) & 1) << r for r in range(16)) for c in range(16)]
    rep_rows, rep_cols = {}, {}
    for r, sig in enumerate(row_sigs):
        if sig:
            rep_rows.setdefault(sig, r)
    for c, sig in enumerate(col_sigs):
        if sig:
            rep_cols.setdefault(sig, c)
    rr, rc = list(rep_rows.values()), list(rep_cols.values())
    pts = [(r, c) for r in rr for c in rc if (row_sigs[r] >> c) & 1]

    def compat(p, q):
        return bool(((row_sigs[p[0]] >> q[1]) & 1) and ((row_sigs[q[0]] >> p[1]) & 1))

    pts.sort(key=lambda p: sum(1 for q in pts if compat(p, q)))
    fooling = []
    for p in pts:
        if all(not compat(p, q) for q in fooling):
            fooling.append(p)
    return rep_rows, rep_cols, row_sigs, col_sigs, rr, rc, fooling


def build_biclique_synth_smt2(bitmask, allow_fooling_shortcut=True):
    """Pure-QF_BV SAT encoding of 8-bit bipartite biclique cover for 256-bit `bitmask`.

    Uses exact duplicate-row/column compression and equi-satisfiable fooling-set
    bit-plane symmetry breaking. When `allow_fooling_shortcut` is True and a fooling
    set of size >= 9 is found (proving boolean rank >= 9), returns smt2=None immediately.
    """
    rep_rows, rep_cols, row_sigs, col_sigs, rr, rc, fooling = _biclique_structure(bitmask)
    if allow_fooling_shortcut and len(fooling) > 8:
        return None, rep_rows, rep_cols, row_sigs, col_sigs, fooling
    lines = ["(set-logic QF_BV)"]
    for r in rr:
        lines.append(f"(declare-const hi{r} (_ BitVec 8))")
    for c in rc:
        lines.append(f"(declare-const lo{c} (_ BitVec 8))")
    # Equi-satisfiable bit-plane permutation symmetry breaking on pairwise-incompatible 1-entries
    for i, (r, c) in enumerate(fooling[:8]):
        lines.append(f"(assert (= ((_ extract {i} {i}) hi{r}) #b1))")
        lines.append(f"(assert (= ((_ extract {i} {i}) lo{c}) #b1))")
    for r in rr:
        rsig = row_sigs[r]
        for c in rc:
            if (rsig >> c) & 1:
                lines.append(f"(assert (distinct (bvand lo{c} hi{r}) #x00))")
            else:
                lines.append(f"(assert (= (bvand lo{c} hi{r}) #x00))")
    lines.append("(check-sat)")
    return "\n".join(lines) + "\n", rep_rows, rep_cols, row_sigs, col_sigs, fooling


def build_biclique_verify_smt2(bitmask, low, high):
    """Closed pure-QF_BV SMT-LIB2 equivalence query over symbolic b : BV8.

    UNSAT iff forall b in 0..255: ((low[b & 15] & high[b >> 4]) != 0) == ((bitmask >> b) & 1 == 1).
    """
    lo_e = _mux16_smt(low, "((_ extract 3 0) b)")
    hi_e = _mux16_smt(high, "((_ extract 7 4) b)")
    cand = f"(distinct (bvand {lo_e} {hi_e}) #x00)"
    spec = f"(= ((_ extract 0 0) (bvlshr (_ bv{bitmask} 256) ((_ zero_extend 248) b))) #b1)"
    return (
        "(set-logic QF_BV)\n"
        "(declare-const b (_ BitVec 8))\n"
        f"(assert (distinct {cand} {spec}))\n"
        "(check-sat)\n"
    )


def verify_biclique_concrete(bitmask, low, high):
    """Exhaustive 256-byte concrete equivalence check over all b in 0..255."""
    if len(low) != 16 or len(high) != 16:
        return False
    if any(type(v) is not int or not 0 <= v < 256 for v in (*low, *high)):
        return False
    return all((((low[b & 15] & high[b >> 4]) != 0) == bool((bitmask >> b) & 1)) for b in range(256))


def verify_biclique_smt2_dual(bitmask, low, high, timeout_ms=_BICLIQUE_TIMEOUT_MS):
    """Strict 2-solver formal commit gate for a candidate (low[16], high[16]) biclique cover.

    Verifies closed pure-QF_BV SMT-LIB2 equivalence with two independent solvers:
      - `pare-bv-sat` + `Bitwuzla` when `pare-bv-sat` is available,
      - `Bitwuzla` + `Z3` when `pare-bv-sat` is unavailable or returns unknown,
      - `pare-bv-sat` + `Z3` if `Bitwuzla` returns unknown.
    Raises RuntimeError on any sat/unsat disagreement between independent solvers.
    """
    smt2 = build_biclique_verify_smt2(bitmask, low, high)
    body = _strip_check_sat(smt2)
    verdicts = {}

    lee_status, _ = _solve_lee_qfbv(smt2, timeout_ms=timeout_ms, want_model=False)
    if lee_status != "unavailable":
        verdicts["pare-bv-sat"] = lee_status

    bz_status, _ = _solve_bitwuzla_qfbv(body, timeout_ms=timeout_ms, want_model=False)
    verdicts["bitwuzla"] = bz_status

    if sum(1 for v in verdicts.values() if v in ("sat", "unsat")) < 2:
        verdicts["z3"] = _solve_z3_qfbv(smt2, timeout_ms=timeout_ms)

    decided = {v for v in verdicts.values() if v in ("sat", "unsat")}
    if len(decided) > 1:
        raise RuntimeError(f"biclique dual-solver soundness alarm: {verdicts}")

    if sum(1 for v in verdicts.values() if v == "unsat") >= 2:
        return "unsat", verdicts
    if sum(1 for v in verdicts.values() if v == "sat") >= 2:
        return "sat", verdicts
    return "unknown", verdicts


def synthesize_biclique_pair(bitmask, timeout_ms=_BICLIQUE_TIMEOUT_MS):
    """Synthesize and dual-solver verify an 8-bit VPSHUFB biclique cover (low[16], high[16]).

    Step 1: 1-solver fast pure-QF_BV SAT synthesis (`pare-bv-sat`, falling back to `Bitwuzla`).
    Step 2: Exhaustive 256-byte concrete check + strict 2-solver formal commit gate.
    Returns (low, high) lists of 16 bytes, or None if disabled or boolean rank > 8.
    """
    if not _sat_biclique_enabled():
        return None
    if not (0 < bitmask < (1 << 256) - 1):
        return None
    if bitmask in _BICLIQUE_CACHE:
        cached = _BICLIQUE_CACHE[bitmask]
        return (list(cached[0]), list(cached[1])) if cached is not None else None
    if len(_BICLIQUE_CACHE) > 16384:
        _BICLIQUE_CACHE.clear()

    smt2, rep_rows, rep_cols, row_sigs, col_sigs, _ = build_biclique_synth_smt2(bitmask)
    if smt2 is None:
        _BICLIQUE_CACHE[bitmask] = None
        return None

    # Step 1: 1-solver fast synthesis
    status, model = _solve_lee_qfbv(smt2, timeout_ms=timeout_ms, want_model=True)
    if status not in ("sat", "unsat"):
        status, model = _solve_bitwuzla_qfbv(_strip_check_sat(smt2), timeout_ms=timeout_ms, want_model=True)

    if status == "unsat":
        _BICLIQUE_CACHE[bitmask] = None
        return None
    if status != "sat":
        return None

    low = [model.get(f"lo{rep_cols[col_sigs[c]]}", 0) & 0xFF if col_sigs[c] else 0 for c in range(16)]
    high = [model.get(f"hi{rep_rows[row_sigs[r]]}", 0) & 0xFF if row_sigs[r] else 0 for r in range(16)]

    # Step 2: Exhaustive 256-byte concrete check + strict 2-solver formal commit gate
    if not verify_biclique_concrete(bitmask, low, high):
        raise RuntimeError(f"biclique synthesis model failed 256-byte concrete check for bitmask={bitmask:#066x}")
    verdict, _ = verify_biclique_smt2_dual(bitmask, low, high, timeout_ms=timeout_ms)
    if verdict != "unsat":
        return None

    _BICLIQUE_CACHE[bitmask] = (tuple(low), tuple(high))
    return low, high


def _class_test(table, **how):
    """Two lookups that share a bit exactly on the bytes with a nonzero entry.

    Uses the fast deterministic row-dedup path for <= 8 distinct non-empty high-nibble rows,
    falling back to pure-QF_BV SAT biclique synthesis (1-solver synth -> 2-solver commit gate)
    for charsets with > 8 distinct non-empty rows and boolean rank <= 8.
    """
    rows = [tuple(map(bool, table[hi << 4:(hi << 4) + 16])) for hi in range(16)]
    kinds = sorted(set(rows) - {(False,) * 16})
    if 0 < len(kinds) <= 8:
        low = [sum(1 << k for k, r in enumerate(kinds) if r[lo]) for lo in range(16)]
        yield "pshufb_pair", {"low": low, "high": [1 << kinds.index(r) if r in kinds else 0 for r in rows], **how}
        return
    if len(kinds) > 8 and _sat_biclique_enabled():
        bitmask = 0
        for b, v in enumerate(table):
            if v:
                bitmask |= 1 << b
        pair = synthesize_biclique_pair(bitmask)
        if pair is not None:
            low, high = pair
            yield "pshufb_pair", {"low": low, "high": high, **how}


def _by_table(p):
    n, w = p.widths[0], p.w
    table = p.run([(x,) for x in range(1 << n)])
    if w == 1:
        ones = [x for x, v in enumerate(table) if v]
        zeros = [x for x, v in enumerate(table) if not v]
        for some, inside in ((ones, True), (zeros, False)):
            if some and some == list(range(some[0], some[0] + len(some))):
                yield "in_range", {"lo": some[0], "hi": some[-1], "inside": inside}
                return
        if n >= 6 and ones and ones[-1] < 64:
            yield "bt", {"mask": sum(1 << x for x in ones)}
        if n == 8:
            yield from _class_test(table, test=True)
        return
    if max(table) < 256:
        if n <= 4:
            yield "pshufb", {"table": [table[x] if x < len(table) else 0 for x in range(16)]}
        elif n == 8 and all(v == (0 if x > 127 else table[x & 15]) for x, v in enumerate(table)):
            yield "pshufb", {"table": table[:16]}
        elif n == 8 and all(v == table[x & 15] for x, v in enumerate(table)):
            yield "pshufb", {"table": table[:16], "nibble": "low"}
        elif n == 8 and all(v == table[x & 240] for x, v in enumerate(table)):
            yield "pshufb", {"table": table[::16], "nibble": "high"}
        elif n == 8:
            low, high = [0] * 16, [0] * 16  # f(x) = low[x & 15] & high[x >> 4], if there is such a pair
            for x, v in enumerate(table):
                low[x & 15] |= v
                high[x >> 4] |= v
            if all(low[x & 15] & high[x >> 4] == v for x, v in enumerate(table)) and len(set(table)) > 2:
                yield "pshufb_pair", {"low": low, "high": high}
            elif len(set(table)) == 2 and 0 in table:
                yield from _class_test(table, hit=max(table))


def _by_set(p):
    """A test of a wide number: a range, or a few numbers below 64."""
    n = p.widths[0]
    small = p.run([(x,) for x in range(64)])
    if any(small) and p.is_(lambda x: small[x] if x < 64 else 0):
        ones = [x for x, v in enumerate(small) if v]
        if ones == list(range(ones[0], ones[0] + len(ones))) and ones[-1] < 63:
            yield "in_range", {"lo": ones[0], "hi": ones[-1]}
        else:
            yield "bt", {"mask": sum(1 << x for x in ones)}
    bounds, stack, seen = {0, 1 << n}, [p.root], set()
    while stack:
        i = stack.pop()
        if i in seen or i in p.leaves:
            continue
        seen.add(i)
        if p.nodes[i]["op"] == "const" and p.nodes[i]["w"] >= n:
            v = int(p.nodes[i]["v"])
            bounds |= {v, v + 1, -v, 1 - v}
        stack += p.nodes[i].get("a", ())
    consts = sorted(bounds)[:40]
    points = sorted({a + b & mask(n) for a in consts for b in consts} | {0})
    values = p.run([(x,) for x in points])
    for truth in (1, 0) if len(set(values)) == 2 else ():
        inside = [x for x, v in zip(points, values) if v == truth]
        if inside and all(v == truth for x, v in zip(points, values) if inside[0] <= x <= inside[-1]):
            after = next((x for x in points if x > inside[-1]), 1 << n)
            yield "in_range", {"lo": inside[0], "hi": after - 1, "inside": bool(truth)}


def _bytes_of(p):
    """Tests and sums over the bytes of one word."""
    n, w = p.widths[0], p.w
    size = n // 8
    split = lambda x: x.to_bytes(size, "little")  # noqa: E731
    if w == 1:
        for truth in (1, 0):
            if p.is_(lambda x: any(v > 127 for v in split(x)) == truth) and truth:
                yield "any_byte_high", {}
        fill = p.run([(int.from_bytes(bytes([v]) * size, "little"),) for v in range(256)])
        if sum(fill) == 1:
            yield "any_byte_equal", {"byte": fill.index(1)}
    if p.is_(lambda x: sum((v >> 7) << i for i, v in enumerate(split(x)))):
        yield "pmovmskb", {}
    if n in (16, 32, 64) and p.is_(lambda x: sum(split(x))):
        yield "psadbw_zero", {}


# -- two and three inputs ------------------------------------------------------------------------

def _lanes(op, x, y, w, lane):
    return sum(op(x >> i & mask(lane), y >> i & mask(lane)) << i for i in range(0, w, lane))


def two_inputs(p):
    (n, k), w = p.widths, p.w
    if w == 1:
        if k == 8 and n % 8 == 0 and n >= 16 and p.is_(lambda x, y: y in x.to_bytes(n // 8, "little")):
            yield "any_byte_equal", {}
        return
    if n == k == w and w >= 8:
        high = 1 << w - 1
        flip = lambda f: lambda x, y: f(x ^ high, y ^ high) ^ high  # noqa: E731
        for name, f, g in (("min", min, flip(min)), ("max", max, flip(max))):
            if p.is_(f):
                yield name, {}
            if p.is_(g):
                yield name, {"signed": True}
        if p.is_(lambda x, y: abs(x - y)):
            yield "absdiff", {}
        if p.is_(lambda x, y: min(x + y, mask(w))):
            yield "add_sat", {}
        if p.is_(lambda x, y: max(x - y, 0)):
            yield "sub_sat", {}
        if w in (8, 16):
            for down in (False, True):
                if p.is_(lambda x, y: x + y + (not down) >> 1):
                    yield "pavg", {"down": down}
        if w >= 16 and w % 8 == 0:
            if p.is_(lambda x, y: _lanes(lambda a, b: a + b & 255, x, y, w, 8)):
                yield "paddb", {}
            if p.is_(lambda x, y: _lanes(lambda a, b: a - b & 255, x, y, w, 8)):
                yield "psubb", {}
            for lane in (8, 16):
                if w > lane:
                    for name, f in (("min", min), ("max", max), ("add_sat", lambda a, b, lane=lane: min(a + b, mask(lane))), ("sub_sat", lambda a, b: max(a - b, 0))):
                        if p.is_(lambda x, y: _lanes(f, x, y, w, lane)):
                            yield name, {"lane": lane}
    if n == k:
        if p.is_(lambda x, y: ~x & y):
            yield "andn", {}
        if n in (32, 64) and w > n and p.is_(lambda x, y: x * y):
            yield "mulx", {}
    if n == w and w in (8, 16, 32, 64) and p.is_(lambda x, y: x << y % w | x >> (w - y % w) if y % w else x):
        yield "rol", {}
    if n == w == 32 and k in (8, 16, 32, 64) and p.is_(lambda x, y: _crc32c(x, y, k)):
        yield "crc32", {}
    if n <= 64 and k <= 64 and max(n, k) >= 8:
        def product(x, y):
            out = 0
            while y:
                out ^= x * (y & -y)
                y &= y - 1
            return out
        if p.is_(product):
            yield "pclmulqdq", {}


def three_inputs(p):
    a, b, c = p.widths
    if a == b == c == p.w and p.w >= 8:
        imm = p.run([(0xF0, 0xCC, 0xAA)])[0] & 255
        if any(all(imm >> i & 1 == imm >> (i ^ bit) & 1 for i in range(8)) for bit in (1, 2, 4)):
            return  # one input does not matter
        pick = lambda x, y, z: sum((imm >> ((x >> i & 1) << 2 | (y >> i & 1) << 1 | z >> i & 1) & 1) << i for i in range(p.w))  # noqa: E731
        if p.is_(pick):
            yield "vpternlog", {"imm": imm}
    if a == b in (8, 16, 32, 64) and c == 1:
        for name, part, sign in (("adc", 0, 1), ("adc_carry", 1, 1), ("sbb", 0, -1), ("sbb_borrow", 1, -1)):
            if (p.w == 1 if part else p.w == a) and p.is_(lambda x, y, z: (x + sign * (y + z) >> a & 1) if part else x + sign * (y + z)):
                yield name, {}


# -- many small inputs ---------------------------------------------------------------------------

SUMS = ("add", "sub", "mul", "shl", "zext", "trunc", "gep", "freeze")


def dot_leaves(nodes, root):
    """The leaves of a sum with constant factors, or None."""
    out, stack, seen = [], [root], set()
    while stack:
        i = stack.pop()
        if i in seen:
            continue
        seen.add(i)
        x = nodes[i]
        op = x["op"]
        if op == "const":
            continue
        factor = op in ("mul", "shl") and any(nodes[a]["op"] == "const" for a in x["a"][0 if op == "mul" else 1:])
        if op in ("add", "sub", "zext", "trunc", "gep", "freeze") and x["w"] > 8 or factor and x["w"] > 8:
            stack += x["a"]
        else:
            out.append(i)
        if len(out) > 32:
            return None
    return sorted(out)


def many_inputs(p):
    if all(n == 8 for n in p.widths):
        zero = p.run([(0,) * len(p.widths)])[0]
        weights = [p.run([tuple(int(i == j) for j in range(len(p.widths)))])[0] - zero & mask(p.w) for i in range(len(p.widths))]
        weights = [k - (1 << p.w) if k >> p.w - 1 else k for k in weights]
        if not zero and all(-64 <= k < 64 and k for k in weights) and p.is_(lambda *x: sum(a * k for a, k in zip(x, weights))):
            yield "pmaddubsw", {"weights": weights}


# -- plug-in -------------------------------------------------------------------------------------

def cuts(contract, limit=3, tables=True):
    """For every node, a few sets of at most `limit` nodes that cut it off. Constants do not count. A load from
    a constant table is an operation on its offset, if `tables` are wanted."""
    out = []
    for i, x in enumerate(contract["body"]["nodes"]):
        if x["op"] == "const":
            out.append([frozenset()])
            continue
        mine, under = [frozenset((i,))], laws.below(contract, i) if tables else x.get("a")
        if under and all(a < i for a in under):
            merged = [frozenset()]
            for a in under:
                merged = {p | q for p in merged for q in out[a] if len(p | q) <= limit}
                merged = sorted(merged, key=lambda s: (len(s), sum(s)))[:CUTS * 2]
            wide = [c for c in merged if not any(d < c for d in merged)]
            mine = wide[:CUTS] + mine
        out.append(mine)
    return out


_known = {}  # shape of a piece -> what its answers look like


def shape(contract, root, leaves):
    """The piece written down, a line per node, operands as numbers of earlier lines or -1, -2, ... for the leaves. The
    same text means the same function of the leaves, with the same constants in it."""
    nodes, number, stack = contract["body"]["nodes"], {n: -1 - j for j, n in enumerate(leaves)}, [root]
    out = [str([nodes[i]["w"] for i in leaves])]
    while stack:
        i = stack[-1]
        if i in number:
            stack.pop()
            continue
        below = laws.below(contract, i)
        todo = [a for a in below if a not in number]
        if todo:
            stack += todo
            continue
        n, e = nodes[i], laws.constant_table(contract, i)
        number[i] = len(out)
        out.append(f"{n['op']} {n['w']} {n.get('v')} {n.get('f')} {[number[a] for a in below]}" + (f" {e['bytes']} {contract['globals'][e['global']]['bytes']}" if e else ""))
        stack.pop()
    return "\n".join(out)


def looks_like(contract, root, leaves, finders):
    """(instruction, parameters) that fit every sample. Loops are unrolled and helpers inlined many times over, so most
    pieces have been seen before."""
    key = (shape(contract, root, leaves), _sat_biclique_enabled())
    if key not in _known:
        if len(_known) > 100000:
            _known.clear()
        p = Piece(contract, root, leaves)
        _known[key] = [x for find in finders for x in find(p)] if p.ok else None
    return _known[key]


class ISACover(RegionHack):
    """Pieces of a region that are one instruction."""
    name = "isa_cover"
    floats = True
    MAX_NODES = 4000

    def accepts(self, region):
        return region.usable and len(region.contract["body"]["nodes"]) <= self.MAX_NODES

    def propose(self, region):
        return next(iter(self.propose_all(region)), None)

    def _live(self, c):
        """Nodes the turn actually uses: what the contract keeps for its own bookkeeping does not count."""
        nodes, body = c["body"]["nodes"], c["body"]
        stack = [x["cond"] for x in c["exits"]] + [p["next"] for p in body.get("phis", ()) if not p["affine"]]
        stack += [n for x in c["exits"] for n in x.get("values", ())] + [n for x in c["exits"] for some in x.get("live_outs", ()) for n in some]
        for e in c["effects"]:
            stack += [e[k] for k in ("guard", "addr", "value", "len", "val", "dst", "src", "lhs", "rhs", "ptr") if k in e] + list(e.get("args", ()))
        seen = set()
        while stack:
            i = stack.pop()
            if i not in seen:
                seen.add(i)
                stack += nodes[i].get("a", ())
        return seen

    def propose_all(self, region):
        c, seen = region.contract, region.scan
        nodes = c["body"]["nodes"]
        if seen is not None and not seen.pieces:
            return []
        live, done, out = self._live(c), set(), []
        sets = cuts(c) if seen is None else seen.pieces  # a scan has looked at more of them, and kept those that fit something
        for root in sorted(live if seen is None else live & seen.pieces.keys(), reverse=True):  # largest pieces first
            x = nodes[root]
            if root in done or not laws.below(c, root) or x["op"] in FREE or x["w"] > 128:
                continue
            options = sorted((s for s in sets[root] if 0 < len(s) <= 3 and root not in s), key=lambda s: (len(s), sum(s)))
            found = None
            wide = dot_leaves(nodes, root) if x["op"] in SUMS and 8 < x["w"] <= 32 else None
            if wide and len(wide) > 2 and all(nodes[i]["w"] == 8 for i in wide) and (seen is None or frozenset(wide) in sets[root]):
                found = self._try(c, root, wide, (many_inputs,), done)
            for s in options if found is None else ():
                found = self._try(c, root, sorted(s), ({1: one_input, 2: two_inputs, 3: three_inputs}[len(s)],), done)
                if found:
                    break
            if found:
                out.append(found)
        return out

    def _try(self, c, root, leaves, finders, done):
        nodes = c["body"]["nodes"]
        inside = laws.cone(c, root, set(leaves))
        if not inside or len(inside) > MAX_OPS or not any(nodes[i]["op"] == "load" for i in inside) and sum(nodes[i]["op"] not in FREE for i in inside) < MIN_OPS or any(nodes[i]["w"] > 128 for i in (*leaves, *inside)):
            return None
        orders = [leaves] if len(leaves) != 2 else [leaves, leaves[::-1]]
        if len(leaves) == 3:
            orders = [sorted(leaves, key=lambda i: (nodes[i]["w"] == 1, i)), sorted(leaves, key=lambda i: (nodes[i]["w"] == 1, -i))]
        for order in orders:
            for op, params in looks_like(c, root, order, finders) or ():
                claim = laws.Cover(root, tuple(order), op, params)
                if laws.check(c, claim, sure=False).ok:
                    done |= inside
                    return Candidate(self.name, claim)
        return None

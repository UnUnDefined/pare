#!/usr/bin/env python3
"""Loops whose state is one to three bits, 64 turns at a time with one carry-less product and one addition per bit.

    python3 -B tools/pare_opt_parsers/prefix_xor.py                 the obligations below, with both solvers, and the spoiled ones
    python3 -B tools/pare_opt_parsers/prefix_xor.py <contracts>     which loops of a survey follow such a law

THE LAW. One bit of state moves by s' = (s & k(x)) ^ c(x), where k and c are functions of the byte x. That is every machine
with two states: toggle (1, 1), set (0, 1), reset (0, 0), keep (1, 0). More states are written as up to three such bits, the
layers, where k and c of a layer may also look at the bits of earlier layers from before the turn. For a block of 64 turns
let K and C be the bits of k and c, s the state in front of the block, and clmul the low half of the carry-less product:

    P = clmul(C, ~0)    G = ~K & (P ^ C)    B = G | K    T, cf = G + B + s    S = P ^ ((T ^ G ^ B) >> 1 | cf << 63)

S has the state after each turn, S << 1 | s the state before it. Bytes for which the loop does something else are marked in
`leave`; the kernel stops in front of the first mark and the original loop takes over.

OBLIGATIONS, each one asked of Bitwuzla and of Z3, which must both say that there is no counterexample:
    O1   one turn: for every state and every byte that is no mark, each layer moves by its k and c      per loop
    O2   the masks have bit i set for the bytes of their class                                          proofs.py, machine code
    O3a  P[i] = P[i-1] ^ C[i], one question per bit
    O3b  if P = (P << 1) ^ C then S = (K & (S << 1 | s)) ^ C; the same for the two shorter forms
    O3c  that recurrence has one solution, so S is what 64 single turns give
    O4   no mark lies below the lowest set bit of `leave`
    O5   each aligned block of 64 bytes holds a byte that the loop reads, and lies in one page
Asking for 64 turns in one question makes Z3 give up after a minute. Split like this all of it takes less than a second.
"""
import argparse
import collections
import ctypes
import hashlib
import itertools
import json
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import z3 as z  # noqa: E402
from pare_contract import census, recognize, region as regions, schema, verify  # noqa: E402
from pare_opt_parsers import kernels  # noqa: E402
from pare_opt_parsers.state_skip import lean, loops_of, outline, unknown, vectorised  # noqa: E402
from pare_opt_x86.planner import COMMON, No, show, spot  # noqa: E402
from pare_x86_core import solver  # noqa: E402

W, ALL = 64, 2 ** 64 - 1
bv = lambda v, w=W: z.BitVecVal(v, w)  # noqa: E731
bit = lambda t, i: z.Extract(i, i, t)  # noqa: E731


# -- the formula, for solvers and for integers ------------------------------------------------------------------------

def clmul_ones(c):
    """The low half of the carry-less product of c with all ones: the sum of ~0 << i over the bits i of c."""
    out = bv(0)
    for i in range(W):
        out = out ^ z.If(bit(c, i) == bv(1, 1), bv(ALL << i & ALL), bv(0))
    return out


def after(P, K, C, s, spoil=0):
    """S of the formula. `s` is a word that is 0 or 1."""
    G = ~K & (P ^ C)
    B = G | K
    wide = z.ZeroExt(1, G) + z.ZeroExt(1, B) + z.ZeroExt(1, s) + bv(spoil, W + 1)
    return P ^ z.Extract(W, 1, wide ^ z.ZeroExt(1, G) ^ z.ZeroExt(1, B))


def block(K, C, s):
    """(state after each turn, state before each turn) for integers."""
    P = C
    for i in (1, 2, 4, 8, 16, 32):
        P = (P ^ P << i) & ALL
    G = ~K & (P ^ C) & ALL
    B = G | K
    T = G + B + s
    S = (P ^ (T ^ G ^ B) >> 1) & ALL
    return S, (S << 1 | s) & ALL


QUOTE, ESCAPE = 34, 92


def one_turn(escapes=True):
    """O1 for the machine {outside, inside, after a backslash} over all bytes, as (hypotheses, goal). The layers are "after a
    backslash", then "inside"; a backslash outside is a mark. With `escapes` off an escaped quote toggles as well: wrong."""
    s, x = z.BitVec("s", 2), z.BitVec("x", 8)
    quote, slash = x == bv(QUOTE, 8), x == bv(ESCAPE, 8)
    step = z.If(s == 0, z.If(quote, bv(1, 2), bv(0, 2)), z.If(s == 1, z.If(quote, bv(0, 2), z.If(slash, bv(2, 2), bv(1, 2))), bv(1, 2)))
    first, second = (lambda t: t == 2), (lambda t: t != 0)
    move = lambda old, k, c: z.Xor(z.And(old, k), c)  # noqa: E731
    given = z.And(z.ULE(s, bv(2, 2)), z.Not(z.And(slash, z.Not(second(s)))))
    want = z.And(first(step) == move(first(s), slash, slash), second(step) == move(second(s), z.BoolVal(True), z.And(quote, z.Not(first(s))) if escapes else quote))
    return given, want


def obligations():
    """name -> the counterexample that must not exist"""
    K, C, P, E, s = z.BitVecs("K C P E s", W)
    low, prefix = z.ULE(s, bv(1)), P == (P << 1) ^ C
    law = lambda S, k=K, c=C: S == (k & (S << 1 | s)) ^ c  # noqa: E731
    out = {}
    given, want = one_turn()
    out["O1 one turn of the three-state machine"] = z.And(given, z.Not(want))
    x, lo, hi = z.BitVec("x", 8), z.BitVec("lo", 8), z.BitVec("hi", 8)
    out["O2 a byte is in the class when its bit is in its row"] = z.And(lo == z.If(z.Extract(3, 0, x) == bv(12, 4), bv(1 << 5, 8), bv(0, 8)), hi == bv(1, 8) << z.ZeroExt(5, z.Extract(6, 4, x)),
                                                                       z.ULT(x, bv(128, 8)), (lo & hi != bv(0, 8)) != (x == bv(92, 8)))
    ladder = clmul_ones(C)
    for i in range(W):
        out[f"O3a bit {i}"] = bit(ladder, i) != ((bit(ladder, i - 1) if i else bv(0, 1)) ^ bit(C, i))
    out["O3b any k and c"] = z.And(low, prefix, z.Not(law(after(P, K, C, s))))
    out["O3b toggles only, no addition"] = z.And(low, prefix, z.Not(law(P ^ -s, bv(ALL))))
    out["O3b no toggles, no product"] = z.And(low, K & C == 0, z.Not(law(after(bv(0), K, C, s))))
    a, b, k, c = z.BitVecs("a b k c", 1)
    out["O3c one solution"] = z.And(a == b, (k & a) ^ c != (k & b) ^ c)
    out["O4 nothing before the first mark"] = z.And(E != 0, E & ((E & -E) - 1) != 0)
    out |= pages()
    return out


def pages(size=64):
    """O5. A is the address of the next byte and n >= 1 the turns that are left. Blocks start at A & ~63 and are read while
    the offset `at` of the block is less than (A & 63) + n."""
    A, n, at = z.BitVecs("A n at", W)
    start, o = A & bv(~63 & ALL), A & bv(63)
    given = z.And(z.UGE(n, bv(1)), z.ULE(n, bv(1 << 57)), at & bv(63) == 0, z.ULT(at, o + n))
    t = z.If(z.ULT(at, o), bv(0), at - o)  # a turn whose byte lies in the block
    page = lambda a: z.LShR(a, bv(12))  # noqa: E731
    return {"O5 the loop reads a byte of each block": z.And(given, z.Not(z.And(z.ULT(t, n), z.ULT(A + t - (start + at), bv(size))))),
            "O5 a block lies in one page": z.And(given, page(start + at) != page(start + at + bv(size - 1)))}


def spoiled():
    """name -> the same with a mistake in it: here both solvers must find the counterexample."""
    K, C, P, E, s = z.BitVecs("K C P E s", W)
    low, prefix = z.ULE(s, bv(1)), P == (P << 1) ^ C
    law = lambda S, k=K: S == (k & (S << 1 | s)) ^ C  # noqa: E731
    given, want = one_turn(escapes=False)
    ladder = clmul_ones(C)
    A, n, at = z.BitVecs("A n at", W)
    return {"O1 an escaped quote toggles": z.And(given, z.Not(want)),
            "O2 the row of another byte": z.And(z.ULT(z.BitVec("x", 8), bv(128, 8)), (z.Extract(3, 0, z.BitVec("x", 8)) == bv(12, 4)) != (z.BitVec("x", 8) == bv(92, 8))),
            "O3a without the bit before": bit(ladder, 7) != bit(C, 7),
            "O3b a carry too much": z.And(low, prefix, z.Not(law(after(P, K, C, s, 1)))),
            "O3b P is any number": z.And(low, z.Not(law(after(P, K, C, s)))),
            "O3b toggles only, but there is a reset": z.And(low, prefix, z.Not(law(P ^ -s))),
            "O3b no product, but there is a toggle": z.And(low, z.Not(law(after(bv(0), K, C, s)))),
            "O4 one turn too many": z.And(E != 0, E & (((E & -E) << 1) - 1) != 0),
            "O5 blocks of 65 bytes": pages(65)["O5 a block lies in one page"],
            "O5 one block more": z.And(z.UGE(n, bv(1)), z.ULE(n, bv(1 << 57)), at & bv(63) == 0, z.ULE(at, (A & bv(63)) + n), z.Not(z.ULT(z.If(z.ULT(at, A & bv(63)), bv(0), at - (A & bv(63))), n)))}


def ask(questions):
    """name -> {bitwuzla, z3}, and the seconds that each of them needed for all."""
    import bitwuzla as bz
    texts, out, spent = solver.as_text(list(questions.items())), {}, collections.Counter()
    for name, text in texts:
        began = time.perf_counter()
        s = z.Solver()
        s.set(timeout=20000)
        s.from_string(text)
        third = str(s.check())
        spent["z3"] += time.perf_counter() - began
        began = time.perf_counter()
        options = bz.Options()
        options.set(bz.Option.TIME_LIMIT_PER, 20000)
        parser = bz.Parser(bz.TermManager(), options, "smt2")
        parser.parse(text, True, False)
        first = str(parser.bitwuzla().check_sat())
        spent["bitwuzla"] += time.perf_counter() - began
        out[name] = {"bitwuzla": first, "z3": third}
    return out, dict(spent)


def check():
    """{proved, refused, seconds}. Proved: every obligation, by both. Refused: every spoiled one, by both."""
    good, spent = ask(obligations())
    bad, _ = ask(spoiled())
    return {"obligations": len(good), "failed": {k: v for k, v in good.items() if set(v.values()) != {"unsat"}}, "spoiled": len(bad), "accepted": {k: v for k, v in bad.items() if set(v.values()) != {"sat"}},
            "seconds": {k: round(v, 3) for k, v in spent.items()}}


# -- states as rows of bits ----------------------------------------------------------------------------------------------

def layers(does, count):
    """codes of the states for the fewest layers (at most 3), or None. does[state][byte] is the next state or None for a mark.
    Bit j of the next state may depend on bits 0 .. j of this one and on the byte."""
    columns = {tuple(row[x] for row in does) for x in range(256)}  # bytes that do the same are one
    if count > 8:
        return None

    def fits(codes, j):
        """Is bit j of the next state a function of bits 0 .. j?"""
        mask = (2 << j) - 1
        for col in columns:
            seen = {}
            for s, t in enumerate(col):
                if t is not None and seen.setdefault(codes[s] & mask, codes[t] >> j & 1) != codes[t] >> j & 1:
                    return False
        return True

    def grow(codes, j, most):
        if len(set(codes)) == count:
            return codes, j
        if j == most:
            return None
        for bits in itertools.product((0, 1), repeat=count):
            if bits[0]:
                break  # the other way round is the same machine
            if len(set(bits)) == 2:
                new = [c | b << j for c, b in zip(codes, bits)]
                if len(set(new)) > len(set(codes)) and fits(new, j):
                    found = grow(new, j + 1, most)
                    if found:
                        return found
        return None

    for most in range(1, 4):
        found = grow([0] * count, 0, most)
        if found:
            return found
    return None


def law(does, codes, count):
    """([k as {row of earlier bits: set}, c likewise] per layer, {code: marks}). As the plugin fills what is free."""
    out = []
    for j in range(count):
        k, c = {}, {}
        for row in range(1 << j):
            k[row], c[row] = set(), set()
            for x in range(256):
                new = [None, None]
                for s, code in enumerate(codes):
                    if code & (1 << j) - 1 == row and does[s][x] is not None:
                        new[code >> j & 1] = codes[does[s][x]] >> j & 1
                zero = new[0] if new[0] is not None else 1 - new[1] if new[1] is not None else 0
                one = new[1] if new[1] is not None else 1 - zero
                if zero:
                    c[row].add(x)
                if zero != one:
                    k[row].add(x)
        out.append((k, c))
    marks = {code: {x for x in range(256) if does[s][x] is None} for s, code in enumerate(codes)}
    return out, marks


def same_law(does, codes, count):
    """Every state and byte once more: the layers give what the machine does."""
    rules, marks = law(does, codes, count)
    for s, code in enumerate(codes):
        for x in range(256):
            if does[s][x] is None:
                if x not in marks[code]:
                    return False
                continue
            new = 0
            for j, (k, c) in enumerate(rules):
                row, old = code & (1 << j) - 1, code >> j & 1
                new |= ((old & (x in k[row])) ^ (x in c[row])) << j
            if new != codes[does[s][x]]:
                return False
    return True


# -- loops ----------------------------------------------------------------------------------------------------------------

MOST = 8
SECONDS = 60
TUNING = {"peel": 8, "again": 8, "min": 64, "alone": 64, "long": 48}  # as in `state_skip`
ASKS = {"avx2", "bmi", "bmi2", "pclmul", "popcnt"}  # `bits` in evis_seq_parsers.cpp. x86-64-v3 alone does not have pclmul
NEEDS = [("64 turns at once give the states of 64 single turns", "proved", "O3 and O4 here, and the machine code in proofs.py"),
         ("each layer moves by its k and c", "proved", "O1 for this loop, and all states and bytes once more in the plugin"),
         ("nothing is read outside of pages that the loop reads", "proved", "O5"), ("nothing is written", "form", "a turn that writes is a mark")]


class Machine:
    """The state of a loop, by trying: a guess that `prove` checks."""

    def __init__(self, c):
        self.c, self.v = c, recognize.View(c)
        v, b = self.v, self.v.b
        ranges = c["footprint"]["ranges"]
        loads = [a for a in v.loads if a.bytes == 1 and ranges[a.effect]["kind"] == "affine" and a.stride == 1]
        if len(loads) != 1:
            raise No("not one byte per turn")
        self.load, self.byte = loads[0], loads[0].value
        if not v.state:
            raise No("no state")
        value = lambda n: v.loop.value(n, v.step.memo, v.loop.frame)  # noqa: E731
        self.others = [a.guard for a in v.loads if a is not self.load] + [a.guard for a in v.stores] + [value(e["guard"]) for e in c["effects"] if e["kind"] not in ("load", "store")]
        self.data = [i for i in range(len(c["exits"])) if v.uses(v.step.exits[i])]
        phis = c["body"]["phis"]
        self.states = [i for i in v.state if v.phis[i].w <= 64]
        while True:
            if not self.states or len(self.states) > 6:
                raise No("no small state")
            grew = self.close([self.start(phis[i]["init"], v.phis[i].w) for i in self.states])
            if grew is None:
                break
            self.states.remove(grew)
        if len(self.states) > 3:
            raise No("more than three values make up the state")
        self.counters = [i for i in v.state if i not in self.states]

    def start(self, node, w):
        t = self.v.loop.value(node, {})
        return [t.val] if t.op == "const" else [0, 1]

    def close(self, starts):
        """Every state that is reached, or the value that takes too many."""
        v = self.v
        self.rows, self.does = list(itertools.product(*starts)), []
        i = 0
        while i < len(self.rows):
            given, row = [(v.phis[p], x) for p, x in zip(self.states, self.rows[i])], []
            for x in range(256):
                fix = [*given, (self.byte, x)]
                if any(v.at(v.step.exits[e], fix) != 0 for e in self.data) or any(v.at(g, fix) != 0 for g in self.others):
                    row.append(None)
                    continue
                new = tuple(v.at(v.step.next[p], fix) for p in self.states)
                if None in new:
                    bad = [p for p, n in zip(self.states, new) if n is None]
                    if x == 0 and i == 0:
                        return bad[0]
                    row.append(None)
                    continue
                if new not in self.rows:
                    self.rows.append(new)
                    for j, p in enumerate(self.states):
                        if len({r[j] for r in self.rows}) > MOST:
                            return p
                    if len(self.rows) > 4 * MOST:
                        return max(self.states, key=lambda p: len({r[self.states.index(p)] for r in self.rows}))
                row.append(self.rows.index(new))
            self.does.append(row)
            i += 1
        if len(self.rows) > MOST:
            return max(self.states, key=lambda p: len({r[self.states.index(p)] for r in self.rows}))
        return None

    def amounts(self):
        """How each counter moves, for every state and byte. More than two ways: the rarer turns become marks."""
        v, b = self.v, self.v.b
        self.moves = {}
        for p in self.counters:
            by, d = [], b.sub(v.step.next[p], v.phis[p])
            for row, does in zip(self.rows, self.does):
                given = [(v.phis[q], x) for q, x in zip(self.states, row)]
                by.append([None if does[x] is None else v.at(d, [*given, (self.byte, x)]) for x in range(256)])
            seen = collections.Counter(m for line in by for m in line if m is not None)
            keep = {m for m, _ in seen.most_common(2)}
            for s, line in enumerate(by):
                for x, m in enumerate(line):
                    if m not in keep:
                        self.does[s][x] = None
            self.moves[p] = by
        for s, row in enumerate(self.does):  # a turn that is a mark now moves nothing
            for x, t in enumerate(row):
                if t is None:
                    for by in self.moves.values():
                        by[s][x] = None

    def prove(self):
        """O1 for this loop, state by state, for every byte that is no mark and any values of counters and invariants. LLVM
        likes to make one exit of "a mark" and "the end of the input". So an exit may be taken, but then a counter alone
        decides about it: it is the same for all states and for all bytes that are no mark."""
        v, b, stats, count = self.v, self.v.b, verify.Stats(), 0
        ends = {}
        table = lambda values, w: recognize.table_term(b, values, w, self.byte)  # noqa: E731
        for row, does, s in zip(self.rows, self.does, range(len(self.rows))):
            stays = [int(t is not None) for t in does]
            if not any(stays):
                continue
            known = {v.phis[p].id: b.const(v.phis[p].w, x) for p, x in zip(self.states, row)}
            now = lambda t: b.rebuild(t, known, {})  # noqa: E731
            given = [now(h) for h in v.hyps] + [b.eq(table(stays, 8), b.const(8, 1))]
            for e in self.data:
                if e not in ends:
                    ends[e] = b.rebuild(v.step.exits[e], {**known, self.byte.id: b.const(8, stays.index(1))}, {})
                    if v.uses(ends[e]):
                        raise No("an exit that depends on more than the byte, the state and counters")
            goals = [(f"exit {e}", b.eq(now(v.step.exits[e]), ends[e])) for e in self.data] + [("no other access", b.inv(now(g))) for g in self.others]
            for j, p in enumerate(self.states):
                goals.append((f"state {j}", b.eq(now(v.step.next[p]), table([self.rows[t][j] if t is not None else 0 for t in does], v.phis[p].w))))
            for p in self.counters:
                goals.append((f"counter {p}", b.eq(b.sub(now(v.step.next[p]), v.phis[p]), table([m or 0 for m in self.moves[p][s]], v.phis[p].w))))
            for name, g in goals:
                count += 1
                if not verify.prove(b, given, g, stats):
                    raise No(f"a turn is not proved to follow the law: {name}")
        return count, stats


def plan_loop(job):
    """(entry, evidence) or (None, why) for one loop. Runs in a process of its own."""
    c, print_ = job

    def late(*_):
        raise TimeoutError
    signal.signal(signal.SIGALRM, late)
    signal.setitimer(signal.ITIMER_REAL, SECONDS)
    try:
        Machine(c)  # free, and enough to say no to most loops
        r = regions.RegionContract(lean(c)).settled()
        c = r.contract
        m = Machine(c)
        m.amounts()
        good = sum(t is not None for row in m.does for t in row)
        if good < 128 * len(m.does):
            raise No("most turns would be left to the loop")
        if len(m.rows) < 2:
            raise No("one state only")
        found = layers(m.does, len(m.rows))
        if not found:
            raise No("the states are no three layers of bits")
        codes, count = found
        if not same_law(m.does, codes, count):
            raise No("the layers do not give the machine")
        goals, stats = m.prove()
        if not r.check().ok:
            raise No("the contract does not hold: " + "; ".join(r.check().problems[:2]))
    except No as e:
        return None, str(e)
    except TimeoutError:
        return None, f"not decided in {SECONDS} s"
    except (verify.Unsupported, KeyError, ValueError, IndexError) as e:
        return None, unknown(e)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    meta, phis = c["metadata"], c["body"]["phis"]
    entry = {"kind": "bits", "loads": spot(c, m.load.effect), "phis": ",".join(str(phis[p]["made_at"][1]) for p in m.states), "layers": count, "codes": ",".join(map(str, codes)),
             "states": ";".join(",".join(map(str, row)) for row in m.rows), "fold": 1, **TUNING}
    rules, marks = law(m.does, codes, count)
    evidence = {"claim": f"{len(m.rows)} states as {count} bits, each with s' = (s & k(x)) ^ c(x)", "k": [{r: show(k[r]) for r in k} for k, _ in rules], "c": [{r: show(c_[r]) for r in c_} for _, c_ in rules],
                "marks": {code: show(x) for code, x in marks.items()}, "goals": goals, "solver_queries": stats.queries, "rewritten": stats.rewritten,
                "preconditions": [{"need": n, "status": s, "by": by} for n, s, by in COMMON + NEEDS],
                "region": meta["region_id"], "contract": r.digest, "function": meta["function"], "demangled": meta.get("demangled", ""), "source": meta.get("source", "")}
    proof = hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest()
    return {"function": meta["function"], "ir": print_, "region": meta["region_id"], "header": meta["header_block"], **entry, "proof": proof}, evidence


def plausible(c):
    """One byte per turn at a stride of one, something carried, and nothing that calls. Most loops are not like that."""
    ranges = c["footprint"]["ranges"]
    steps = [(e["bytes"], r.get("stride_bytes")) for e, r in zip(c["effects"], ranges) if e["kind"] == "load" and r["kind"] == "affine"]
    return steps.count((1, 1)) == 1 and any(not p["affine"] for p in c["body"]["phis"]) and not schema.has_float(c) and not schema.guarded(c)


def make(contracts, prints, workers=1, only=None):
    """(entries, evidence by proof id, refusals). `prints`: function -> its fingerprint."""
    from pare_opt_parsers import proofs
    proofs.ensure()
    jobs, refused, taken = [], collections.Counter(), vectorised(contracts)
    regions_ = schema.load(contracts, check=False).contracts
    loops_in = loops_of(regions_)
    for c in regions_:
        name = c["metadata"].get("function")
        if c["kind"] == "loop" and c["contract_complete"] and name in prints and plausible(c) and (not only or only(c)):
            has = (c["metadata"].get("target") or {}).get("enabled")
            if has is not None and not ASKS <= set(has):  # the plugin would refuse it, and a run of `state_skip` may do there
                refused["the function is not compiled for AVX2, BMI2 and PCLMULQDQ"] += 1
            elif c["metadata"].get("innermost") and (name, c["metadata"].get("source")) in taken:
                refused["LLVM makes vector code of this loop by itself"] += 1
            else:
                jobs.append((c, prints[name]))
    entries, evidence = [], {}
    for entry, more in census.in_processes(plan_loop, jobs, workers):
        if entry is None:
            refused[more[:110]] += 1
        else:
            entries.append(outline(entry, loops_in[entry["function"]]))
            evidence[entry["proof"]] = more
    entries.sort(key=lambda e: (e["function"], e["header"]))
    return entries, evidence, refused


def main(argv):
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("contracts", nargs="?")
    a = a.parse_args(argv)
    r = check()
    print(f'{r["obligations"]} obligations, failed: {r["failed"] or "none"}; seconds {r["seconds"]}')
    print(f'{r["spoiled"]} spoiled ones, accepted by a solver: {r["accepted"] or "none"}')
    if a.contracts:
        names = {c["metadata"].get("function") for c in schema.load(a.contracts, check=False).contracts}
        entries, evidence, refused = make(a.contracts, dict.fromkeys(names, ""))
        for e in entries:
            x = evidence[e["proof"]]
            print(f'{x["demangled"] or e["function"]} {e["region"]}: {x["claim"]}, codes {e["codes"]} for {e["states"]}, marks {x["marks"]}')
        for why, n in refused.most_common():
            print(f"{n:5} {why}")
    return 0 if not r["failed"] and not r["accepted"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

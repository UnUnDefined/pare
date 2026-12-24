#!/usr/bin/env python3
"""Proofs of the kernels, each by Bitwuzla and by Z3. Nobody in `native/` and nothing remembered has to be believed.

    python3 -B tools/pare_opt_synth/proofs.py [--model]

  skeleton   Once for `map` and once for `checked`: the machine code around the three spots, for all lengths, contents and
             addresses. f and `legal` are unknown functions there. The kernel writes the same bytes in the same order as the
             loop in `codegen.py`, returns the same number, and reads only src[0..n).
  outline    For every kernel: outside the spots it is that code, instruction by instruction, and its table is f.
  lane       For every kernel: the bytes in its spots, executed on 32 unknown bytes. Lane i of the result depends on byte i
             only, all lanes are the same function, and that function is f on all legal bytes. The test says yes for 32 legal
             bytes and for nothing else. No constant is lost on the way round.

The meaning of the instructions comes from `pare_x86_core/x86sem.py` and from the few lines here. `against_cpu` compares every
kind of instruction with this processor, and `x86model.py` proves the vector instructions equal to Anthropic's x86-model.

Taken for granted: src[0..n) can be read, dst[0..n) can be written and is not the kernel's own code, and, for a plain map whose
table has gaps, that no illegal byte comes in.
"""
import argparse
import ctypes
import dataclasses
import functools
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import iced_x86 as iced  # noqa: E402
import z3 as z  # noqa: E402
from pare_opt_synth import codegen as G, program as P  # noqa: E402
from pare_x86_audit import binary_check  # noqa: E402
from pare_x86_core import solver  # noqa: E402
from pare_x86_core.solver import bv, byte_of, conj, disj, extract, from_bytes, require  # noqa: E402

X = binary_check.private("pare_x86_core.x86sem")  # a copy: what is added here stays here
M = iced.Mnemonic


# -- instructions that x86sem.py lacks, or keeps in one piece of 256 bits where bytes are wanted --------------------------------

def _bits8(op, a, b):
    """`and`, `or`, `xor` of two bytes. Where the second is a constant, bits that it decides are not looked at."""
    if not z.is_bv_value(b):
        return {"and": lambda: a & b, "or": lambda: a | b, "xor": lambda: a ^ b}[op]()
    k, out, i = b.as_long(), [], 0
    while i < 8:
        j = i
        while j < 8 and k >> j & 1 == k >> i & 1:
            j += 1
        part, one = extract(j - 1, i, a), k >> i & 1
        out.append(part if one == (op == "and") else ~part if op == "xor" else bv(-one, j - i))
        i = j
    return from_bytes(out)


def _logic(op):
    return X._binary(X._each(8, lambda a, b: _bits8(op, a, b) if not z.is_bv_value(a) else _bits8(op, b, a)), op == "xor")


def _shift_words(st, ins):
    """vpsrlw by a constant below 8, byte by byte."""
    n, v = ins.immediate(2), X.lanes(st.vreg(ins.op1_register), 8)
    require(ins.op2_kind == iced.OpKind.IMMEDIATE8 and 0 < n < 8, "a shift that no body uses")
    out = []
    for low, high in zip(v[::2], v[1::2]):
        out += [z.Concat(extract(n - 1, 0, high), extract(7, n, low)), z.Concat(bv(0, n), extract(7, n, high))]
    st.set_vreg(ins.op0_register, from_bytes(out), X.vex(ins))
    return X._fall(ins)


INVERSE = [bv(v, 8) for v in P.INVERSE]  # by its definition: `program.py` searches for the b with a * b = 1


def _affine(inverse):
    def run(st, ins):
        a, b = X._sources(st, ins, 1)
        c, out = ins.immediate(ins.op_count - 1), []
        for i, x in enumerate(X.lanes(a, 8)):
            x, matrix = X.mux(INVERSE, x) if inverse else x, X.lanes(X.lanes(b, 64)[i // 8], 8)
            for k in range(8):
                row, bit = matrix[7 - k], bv(c >> k & 1, 1)
                for j in range(8):
                    if not z.is_bv_value(row):
                        bit = bit ^ extract(j, j, row) & extract(j, j, x)
                    elif row.as_long() >> j & 1:
                        bit = bit ^ extract(j, j, x)
                out.append(bit)
        st.set_vreg(ins.op0_register, from_bytes(out), X.vex(ins))
        return X._fall(ins)
    return run


def _test(st, ins):
    """vptest of a register with itself: ZF says that it is 0."""
    require(ins.op0_register == ins.op1_register, "vptest of two registers")
    st.result_flags(st.vreg(ins.op0_register))
    for f in ("CF", "SF", "PF", "OF", "AF"):
        st.set_flag(f, z.BoolVal(f == "CF"))
    return X._fall(ins)


X._EXEC.update({
    M.VPAND: _logic("and"), M.VPOR: _logic("or"), M.VPXOR: _logic("xor"), M.VPSRLW: _shift_words, M.VPTEST: _test,
    M.VPADDUSB: X._binary(X._each(8, lambda a, b: z.If(z.ULT(a + b, a), bv(255, 8), a + b))),
    M.VGF2P8AFFINEQB: _affine(False), M.VGF2P8AFFINEINVQB: _affine(True),
})


# -- the skeleton ----------------------------------------------------------------------------------------------------------------

F, LEGAL = z.Function("f", z.BitVecSort(8), z.BitVecSort(8)), z.Function("legal", z.BitVecSort(8), z.BoolSort())
SRC, DST, N, TABLE = z.BitVecs("src dst n table", 64)
MEMORY = z.Array("memory", z.BitVecSort(64), z.BitVecSort(8))
APART = z.UGE(DST - SRC - bv(1), bv(31))  # dst does not start 1 to 31 bytes after src
BLOCK = 32


def template(kind):
    """The kernel around empty spots, except that the test must be there to set a flag."""
    table = bytes(range(256))
    asm = G.frame(kind, [], ["vptest ymm0, ymm0"] if kind == "checked" else [], [], table, P.ALL, [])
    code, labels = G.elf.assemble("template", asm)
    return G.Kernel("template", kind, table, P.ALL, (), (), asm, code, labels)


def _sum(t):
    """A sum of 64-bit terms as (list of terms, constant)."""
    if z.is_bv_value(t):
        return [], t.as_long()
    if t.decl().kind() == z.Z3_OP_BADD:
        parts = [_sum(c) for c in t.children()]
        return [x for p, _ in parts for x in p], sum(k for _, k in parts) % 2**64
    return [t], 0


class World(X.Env):
    """Memory is one unknown array and the list of what was written since. An access names its object: src, dst or the table."""

    def __init__(self, proof, writes=()):
        self.proof, self.writes = proof, list(writes)

    def fork(self):
        return World(self.proof, self.writes)

    def fresh(self, name, bits=None):
        return self.proof.fresh(name, bits)

    def code_address(self, offset):
        require(offset == self.proof.k.labels[".Ltable"], "the skeleton uses something else than its table")
        return TABLE

    def load(self, st, addr, n, align, ip):
        terms, k = _sum(addr)
        rest = [t for t in terms if not any(z.eq(t, o) for o in (SRC, TABLE))]
        require(len(rest) == 1 and len(terms) == 2 and align == 1, "a load of a strange shape")
        if any(z.eq(t, TABLE) for t in terms):
            b = rest[0]
            while b.decl().kind() == z.Z3_OP_ZERO_EXT:
                b = b.arg(0)
            require(b.size() == 8 and n == 1 and k in (0, 256), "a load behind the tables")
            return z.If(LEGAL(b), bv(1, 8), bv(0, 8)) if k else F(b)
        require(k == 0 and not self.writes, "a load after a store")
        self.proof.owe(f"read@{ip:#x}", st, conj(z.ULT(rest[0], N), z.ULE(bv(n), N - rest[0])))
        out = [z.Select(MEMORY, SRC + rest[0] + bv(j)) for j in range(n)]  # one way to write an address: equal bytes are equal terms
        if self.proof.k.kind == "map":
            st.pc += [LEGAL(b) for b in out]  # what a plain map takes for granted
        return from_bytes(out)

    def store(self, st, addr, n, value, align, ip):
        terms, k = _sum(addr)
        rest = [t for t in terms if not z.eq(t, DST)]
        require(len(rest) == 1 and len(terms) == 2 and k == 0 and align == 1, "a store of a strange shape")
        self.writes += [(DST + rest[0] + bv(j), byte_of(value, j)) for j in range(n)]


class Skeleton:
    """Two loops, cut at their heads. The state at a head is an index i such that memory is what the reference loop leaves after i
    turns. From there to the next head, or to the end, the kernel has to do what the reference does in one turn, or in 32."""

    def __init__(self, k):
        self.k, self.ins, self.claims, self.count, self.at = k, G.decode(k), [], 0, {k.labels[f".L{n}"]: n for n in ("scalar", "loop", "done")}
        self.spots = {a: (n, b) for n, (a, b) in G.spots(k).items()}
        require(len(self.spots) == 3 or k.kind == "map", "two spots at one place")

    def fresh(self, what, bits=None):
        self.count += 1
        return z.Bool(f"{what}.{self.count}") if bits is None else z.BitVec(f"{what}.{self.count}", bits)

    def owe(self, what, st, goal):
        self.claims.append((f"{self.k.kind} {self.start}: {what}.{len(self.claims)}", conj(*st.pc, z.Not(goal))))

    def run(self):
        for self.start in ("entry", "scalar", "loop"):
            st = X.State.symbolic(f"{self.start}_", World(self))
            st.gpr[X.RDI], st.gpr[X.RSI], st.gpr[X.RDX] = SRC, DST, N
            i, limit, self.turns = z.BitVec("i", 64), st.gpr[9], 0
            if self.start != "entry":
                st.gpr[X.RAX], st.gpr[8] = i, TABLE
                st.pc += self.head(self.start, i, limit)
                self.turns = 1 if self.start == "scalar" else BLOCK
            self.i, self.limit, self.before = i, limit, st.fork()
            self.walk(st)
        # A block is loaded at once, the reference loads byte t at src + i + t after it stored to dst + i + s for all s < t. None of
        # these is that byte, so it reads what the block has: first what cancels, then what is left.
        a, u, v, s, t = z.BitVecs("a u v s t", 64)
        self.claims.append((f"{self.k.kind}: a + u == a + v only if u == v", conj(a + u == a + v, u != v)))
        self.claims.append((f"{self.k.kind}: every byte of a block is still there", conj(APART, z.ULT(s, t), z.ULT(t, bv(BLOCK)), (DST - SRC) + s == t)))
        return self.claims

    @staticmethod
    def head(name, i, limit):
        if name == "loop":
            return [z.ULE(bv(G.PEEL + BLOCK), N), limit == N - bv(BLOCK), z.ULE(i, limit), APART]
        return [z.ULT(i, limit), disj(limit == N, conj(limit == bv(G.PEEL), z.ULE(bv(G.PEEL + BLOCK), N), APART))]

    def walk(self, st):
        work = [(self.k.labels[f".L{self.start}"] if self.start != "entry" else 0, st, True)]
        while work:
            ip, st, first = work.pop()
            if ip in self.at and not first:
                self.stop(self.at[ip], st)
                continue
            if ip in self.spots and not (first and ip not in self.ins):
                name, end = self.spots[ip]
                self.spot(name, st)
                if end != ip:
                    work.append((end, st, False))
                    continue
            outs = X.execute(st, self.ins[ip])
            for cond, target in outs:
                branch = st.fork() if len(outs) > 1 else st
                if cond is not None:
                    branch.pc.append(cond)
                work.append((target, branch, False))

    def spot(self, name, st):
        """What `lane_claims` shows about the real code in this place."""
        x = [byte_of(st.vec[0], t) for t in range(BLOCK)]
        for i in range(16):
            if name != "check" or i:
                st.vec[i] = self.fresh("vector", 256)
        if name == "setup":
            return
        st.gpr[X.RCX] = self.fresh("rcx", 64)
        st.flags = {f: self.fresh(f) for f in X.FLAGS}
        if name == "check":
            st.pc.append(st.flags["ZF"] == conj(*[LEGAL(b) for b in x]))
        else:
            st.vec[0] = from_bytes([z.If(LEGAL(b), F(b), self.fresh("junk", 8)) for b in x])

    def stop(self, name, st):
        rax, limit, w = st.gpr[X.RAX], st.gpr[9], st.env.writes
        for r in range(16):
            if r not in (X.RAX, X.RCX, 8, 9):
                require(z.eq(st.gpr[r], self.before.gpr[r]), f"register {r} changes")
        if self.start == "entry":
            require(not w, "a store before the loop")
            self.owe(f"to {name}", st, conj(rax == bv(0), N == bv(0) if name == "done" else conj(name == "scalar", st.gpr[8] == TABLE, *self.head(name, rax, limit))))
            return
        i, turns = self.i, self.turns
        byte = [z.Select(MEMORY, SRC + i + bv(t)) for t in range(turns)]
        good = conj(*[LEGAL(b) for b in byte])
        require(len(w) in (0, turns), "not one store for every turn")
        if w:
            self.owe(f"turns to {name}", st, conj(good, rax == i + bv(turns)))
            for t, (addr, value) in enumerate(w):
                self.owe(f"store {t} to {name}", st, conj(addr == DST + i + bv(t), value == F(byte[t])))
        else:
            self.owe(f"nothing to {name}", st, conj(z.Not(good), rax == i))
        if name == "done":  # the reference stops here as well
            self.owe("result", st, conj(rax == N) if w else conj(z.Not(LEGAL(byte[0])), turns == 1))
            return
        self.owe(f"state at {name}", st, conj(st.gpr[8] == TABLE, *self.head(name, rax, limit)))
        # It ends: i grows inside a loop, there is one way from the first loop to the second, and from there back only for good.
        self.owe(f"progress to {name}", st, {("scalar", "scalar"): conj(z.UGT(rax, i), limit == self.limit), ("scalar", "loop"): self.limit != N,
                                             ("loop", "scalar"): limit == N, ("loop", "loop"): z.UGT(rax, i)}[self.start, name])


conj_ = conj


def conj(*parts):  # noqa: F811  plain Python truth values are welcome in the goals above
    return conj_(*[z.BoolVal(p) if isinstance(p, bool) else p for p in parts])


# -- a kernel on top of it -------------------------------------------------------------------------------------------------------

class Constants(X.Env):
    """The spots read their constants, by name, and write nothing."""

    def __init__(self, k):
        self.k, self.homes = k, {k.labels[n] for n in k.labels if n.startswith(".Lc") and n[3:].isdigit()}

    def fork(self):
        return self

    def code_address(self, offset):
        return bv(offset)

    def load(self, st, addr, n, align, ip):
        require(z.is_bv_value(addr) and n == 32 and addr.as_long() in self.homes, "a body reads something else than its constants")
        at = addr.as_long()  # kernels start at a multiple of 32
        require(at % 32 == 0 and at + 32 <= len(self.k.code_bytes), "a constant that is not aligned")
        return bv(int.from_bytes(self.k.code_bytes[at:at + 32], "little"), 256)

    def store(self, *_):
        raise solver.Reject("a body that writes to memory")


def table_term(values, x, bits=8):
    return X.mux([bv(v, bits) for v in values], x)


def legal_term(legal, x):
    return z.BoolVal(True) if legal == P.ALL else table_term([legal >> i & 1 for i in range(256)], x, 1) == bv(1, 1)


def read_term(reading, y):
    return y == bv(255, 8) if reading == "ones" else y == bv(0, 8) if reading == "zeros" else z.ULT(y, bv(128, 8))


def _lane(value, bytes_in, x):
    """The one function of x that every lane of `value` is of its own byte."""
    symbols, out = solver.Symbols(), None
    for i, b in enumerate(bytes_in):
        y = byte_of(value, i)
        require(symbols(y) <= {b.decl().name()}, f"lane {i} looks at another lane")
        y = z.substitute(y, (b, x))
        out = y if out is None else out
        require(z.eq(out, y), f"lane {i} does something else")
    return out


def lane_claims(k):
    """The machine code in the spots of a kernel."""
    ins, spots, st = G.decode(k), G.spots(k), X.State.symbolic("", Constants(k))

    def run(start, end):
        while start < end:
            ((cond, start),) = X.execute(st, ins[start])
            require(cond is None, "a branch in a spot")
        require(start == end, "a spot ends inside an instruction")

    start = st.fork()
    run(*spots["setup"])
    homes = {i: v for i, v in enumerate(st.vec) if not z.eq(v, start.vec[i])}
    require(0 not in homes and all(z.is_bv_value(v) for v in homes.values()), "the setup does more than load constants")
    require(all(z.eq(a, b) for a, b in zip(st.gpr, start.gpr)) and all(st.flags[f] is start.flags[f] for f in X.FLAGS), "the setup changes a register")
    x, data = z.BitVec("x", 8), [z.BitVec(f"b{i}", 8) for i in range(32)]
    st.vec[0], legal = from_bytes(data), legal_term(k.legal, x)
    if k.kind == "checked":
        begin, end = spots["check"]
        inside = [i for i in ins if begin <= i < end]
        reading = k.checker[0]
        first = inside[-len(G.READ[reading])]
        run(begin, first)
        r = iced.RegisterExt.number(ins[first].op0_register if reading == "zeros" else ins[first].op1_register)
        kept = st.vec[r]
        yield "test", read_term(reading, _lane(kept, data, x)) != legal
        w = st.vec[r] = z.BitVec("tested", 256)  # these two instructions for any 32 results
        run(first, end)
        given = [disj(byte_of(w, i) == bv(0, 8), byte_of(w, i) == bv(255, 8)) for i in range(32)] if reading == "ones" else []
        yield "all 32", conj(*given, st.peek("ZF") != conj(*[read_term(reading, byte_of(w, i)) for i in range(32)]))
        st.vec[r] = kept
    run(*spots["body"])
    yield "body", conj(legal, _lane(st.vec[0], data, x) != table_term(k.table, x))
    require(all(z.eq(st.vec[i], v) for i, v in homes.items()), "a constant is lost")
    require(all(z.eq(a, b) for i, (a, b) in enumerate(zip(st.gpr, start.gpr)) if i != X.RCX), "a body changes a register")


def outline(k):
    """The kernel is the proved skeleton with other spots, and its data is what the skeleton calls f and `legal`."""
    require(G.outline(k) == _template_outline(k.kind), "the code around the spots is not the proved one")
    at = k.labels[".Ltable"]
    data = k.code_bytes[at:at + 512]
    require(at % 32 == 0 and all(data[x] == k.table[x] for x in range(256) if k.legal >> x & 1), "the table of the kernel is not f")
    require(k.kind == "map" or all(data[256 + x] == (k.legal >> x & 1) for x in range(256)), "the kernel has other legal bytes")
    ends = max(b for _, b in G.spots(k).values())
    require(ends <= k.labels[".Lend"] <= at, "code behind the end")


@functools.lru_cache(None)
def _template_outline(kind):
    return G.outline(template(kind))


def program_claims(program, table, legal=P.ALL):
    """forall x in D: program(x) == f(x), for the program before it is machine code. The meaning of a step is said once more here."""
    x = z.BitVec("x", 8)
    r = [x]
    for s in program:
        op = s[0]
        if op == "k":
            v = bv(s[1], 8)
        elif op == "srl4":
            v = z.LShR(r[s[1]], bv(4, 8))
        elif op == "shuf":
            v = z.If(z.ULT(r[s[2]], bv(128, 8)), table_term(s[1], extract(3, 0, r[s[2]])), bv(0, 8))
        elif op in P.GFNI:
            y = r[s[3]] if op == "aff" else X.mux(INVERSE, r[s[3]])
            v = from_bytes([functools.reduce(lambda a, j: a ^ extract(j, j, y), [j for j in range(8) if s[1] >> 8 * (7 - i) + j & 1], bv(s[2] >> i & 1, 1)) for i in range(8)])
        else:
            a, b = r[s[1]], r[s[2]]
            v = {"xor": lambda: a ^ b, "and": lambda: a & b, "or": lambda: a | b, "add": lambda: a + b, "sub": lambda: a - b, "subs": lambda: z.If(z.ULE(a, b), bv(0, 8), a - b),
                 "adds": lambda: z.If(z.UGT(a, bv(255, 8) - b), bv(255, 8), a + b), "min": lambda: z.If(z.ULE(a, b), a, b), "max": lambda: z.If(z.ULE(a, b), b, a),
                 "eq": lambda: z.If(a == b, bv(255, 8), bv(0, 8)), "gt": lambda: z.If(a > b, bv(255, 8), bv(0, 8))}[op]()
        r.append(v)
    return [("body", conj(legal_term(legal, x), r[-1] != table_term(table, x)))]


@dataclasses.dataclass(frozen=True)
class Verdict:
    """What both solvers say about the claims of one thing. `digest` names the exact text of all its queries."""
    proved: bool
    queries: int
    digest: str = ""
    why: str = ""
    answers: tuple = ()  # (claim, Bitwuzla, Z3) for every claim that is not `unsat` twice


def decide(named, budget_ms=60000):
    """{name: a function that returns its [(claim, query)]} -> {name: Verdict}. One solver process, and equal queries are asked once."""
    texts, asked, out = {}, {}, {}
    for name, queries in named.items():
        try:
            mine = solver.as_text(list(queries()))
            require(bool(mine), "nothing to prove")
        except solver.Reject as e:
            out[name] = Verdict(False, 0, why=str(e))
            continue
        texts[name] = mine
        for _, q in mine:
            asked.setdefault(q, f"q{len(asked)}")
    if asked:
        r = solver.decide([(n, q) for q, n in asked.items()], jobs=1, budget_ms=budget_ms, stop_early=False)
        require(not r["missing"], "a query without an answer")
        for name, mine in texts.items():
            bad = tuple((claim, *r["failed"][asked[q]]) for claim, q in mine if asked[q] in r["failed"])
            text = "\0".join(f"{claim}\0{q}" for claim, q in mine)
            out[name] = Verdict(not bad, len(mine), solver.digest(text.encode()), "; ".join(b[0] for b in bad[:5]), bad)
    return {n: out[n] for n in named}


@functools.lru_cache(None)
def skeletons():
    return decide({kind: lambda kind=kind: Skeleton(template(kind)).run() for kind in ("map", "checked")})


def kernel_claims(k):
    outline(k)
    return list(lane_claims(k))


def prove(kernels):
    """symbol -> Verdict. Everything rests on the skeletons, which are proved once in the life of a process."""
    for kind, v in skeletons().items():
        require(v.proved, f"the skeleton for `{kind}` has no proof: {v.why}")
    return decide({k.symbol: lambda k=k: kernel_claims(k) for k in kernels})


# -- instructions and this processor -----------------------------------------------------------------------------------------------

def encodings(kernels):
    """One example for every kind of instruction in the kernels: mnemonic, kinds of the operands and constant."""
    out = {}
    for k in kernels:
        for ip, i in G.decode(k).items():
            key = i.mnemonic, tuple(i.op_kind(n) for n in range(i.op_count)), i.memory_size, i.immediate(i.op_count - 1) if i.op_count and i.op_kind(i.op_count - 1) == iced.OpKind.IMMEDIATE8 else 0
            out.setdefault(key, k.code_bytes[ip:ip + i.len])
    return list(out.values())


def against_cpu(kernels, trials=60, seed=0):
    mc = binary_check.private("pare_x86_core.model_check")
    mc.X = X
    return mc.check_instructions(encodings(kernels), trials, seed=seed)


def main(argv):
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--model", action="store_true", help="x86-model as well (minutes)")
    a = a.parse_args(argv)
    from pare_opt_synth import bench, functions
    began, ok = time.time(), True
    for kind, v in skeletons().items():
        print(f"{'proved' if v.proved else 'FAILED':7} skeleton {kind:24} {v.queries:4} queries  {v.why}")
        ok &= v.proved
    kernels = {(f.name, "gfni" in fe): bench.make(f, fe) for f in functions.D1 + functions.TRAIN for fe in ({"avx2", "gfni"}, {"avx2"})}
    got = prove(kernels.values())
    for (name, gfni), k in kernels.items():
        v = got[k.symbol]
        print(f"{'proved' if v.proved else 'FAILED':7} {name:26} {'gfni' if gfni else 'avx2'} {v.queries:4} queries  {v.why}")
        ok &= v.proved
    cpu = against_cpu(kernels.values())
    print(f"{cpu['instructions']} kinds of instructions agree with this processor in {cpu['runs']} runs" if not cpu["mismatches"] else f"FAILED {cpu['mismatches']}")
    ok &= not cpu["mismatches"]
    if a.model:
        from pare_opt_synth import x86model
        ok &= x86model.main([]) == 0
    print(f"{time.time() - began:.0f} s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

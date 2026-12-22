"""The LLVM IR text both loop rewriters read and write.

Lines that rustc's LLVM prints are matched in full or rejected; nothing is inferred from
a part of one.  Numeric SSA names keep their original order, and the native LLVM verifier
checks dominance, phis and types of the result before any object is emitted.
"""

import re

import z3 as z

from .llvm_cstr import constant
from .solver import Reject, require

NAME = r"[-a-zA-Z$._0-9]+"
V = "%" + NAME
A = rf"(?:{V}|-?\d+|true|false)"
ASSIGN = re.compile(rf"({V}) = (.*)")
PHI = re.compile(rf"phi (i\d+|ptr) \[ ({A}), %({NAME}) \], \[ ({A}), %({NAME}) \]")
BR = re.compile(rf"br i1 ({V}), label %({NAME}), label %({NAME})")
GEP = re.compile(
    rf"getelementptr inbounds (?:nuw )?(i8|i64|\[8 x i8\]), ptr ({V}), i64 ({A})"
)
LOAD = re.compile(rf"load i(1|8|64), ptr ({V}), align \d+")
CMP = re.compile(rf"icmp (?:samesign )?(eq|ne|[us][lg][et]) (ptr|i\d+) ({A}), ({A})")
ARITH = re.compile(
    rf"(or|and|xor|add|sub|mul|shl|lshr) (?:(?:nuw|nsw|disjoint|exact) )*i(\d+) ({A}), ({A})"
)
CAST = re.compile(rf"(trunc|zext) (?:(?:nuw|nsw|nneg) )*i(\d+) ({A}) to i(\d+)")
SELECT = re.compile(rf"select i1 ({A}), i(\d+) ({A}), i\2 ({A})")
OV = re.compile(
    rf"(?:tail )?call \{{ i(64|128), i1 \}} @llvm.u(add|mul).with.overflow.i\1\(i\1 ({A}), i\1 ({A})\)"
)
ADC = re.compile(
    rf"(?:tail )?call \{{ i8, i64 \}} @llvm.x86.addcarry.64\(i8 ({A}), i64 ({A}), i64 ({A})\)"
)
EXTRACT = re.compile(rf"extractvalue \{{ i\d+, i\d+ \}} ({V}), ([01])")
FUNCTION = re.compile(
    rf"^(define [^\n@]*@({NAME})\([^\n]*?\) [^\n]*?#(\d+)[^\n]*\{{\n)(.*?)^\}}",
    re.M | re.S,
)
LABEL = re.compile(rf"^({NAME}):[^\n]*\n", re.M)
SWITCH = re.compile(rf"switch i8 ({V}), label %({NAME}) \[")
CASE = re.compile(rf"i8 (-?\d+), label %({NAME})")
CONSTANT = re.compile(
    rf"^@({NAME}) = (?:private|internal) (?:unnamed_addr )?constant \[(128|256) x i(1|8)\] (.*)$", re.M)


def clean(line):
    return line.strip().split(", !", 1)[0]


def names(s):
    return set(re.findall(V, s))


def bv(n, w):
    return z.BitVecVal(int({"true": "1", "false": "0"}.get(n, n)), w)


def bit(p):
    return z.If(p, bv(1, 1), bv(0, 1))


def resize(x, w):
    if x.size() == w:
        return x
    return z.ZeroExt(w - x.size(), x) if w > x.size() else z.Extract(w - 1, 0, x)


def compare(pred, a, b):
    return {"eq": a == b, "ne": a != b, "ult": z.ULT(a, b), "ule": z.ULE(a, b),
            "ugt": z.UGT(a, b), "uge": z.UGE(a, b), "slt": a < b, "sle": a <= b,
            "sgt": a > b, "sge": a >= b}[pred]


def value(env, x, w):
    if x.startswith("%"):
        require(x in env and z.is_bv(env[x]) and env[x].size() == w, "unbound operand")
        return env[x]
    return bv(x, w)


def lift(rhs, env):
    """Lift only side-effect-free, total bit operations. Dropping a poison
    flag is a refinement. Masked out-of-range shifts have SMT-LIB semantics
    on the poison arm and select discards that arm."""
    if m := ARITH.fullmatch(rhs):
        op, w, x, y = m.groups()
        w = int(w)
        a, b = value(env, x, w), value(env, y, w)
        return {
            "add": z.BitVecRef.__add__,
            "sub": z.BitVecRef.__sub__,
            "mul": z.BitVecRef.__mul__,
            "and": z.BitVecRef.__and__,
            "or": z.BitVecRef.__or__,
            "xor": z.BitVecRef.__xor__,
            "lshr": z.LShR,
            "shl": z.BitVecRef.__lshift__,
        }[op](a, b)
    if m := CAST.fullmatch(rhs):
        return resize(value(env, m[3], int(m[2])), int(m[4]))
    if (m := CMP.fullmatch(rhs)) and m[2] != "ptr":
        w = int(m[2][1:])
        a, b = value(env, m[3], w), value(env, m[4], w)
        return bit(compare(m[1], a, b))
    if m := SELECT.fullmatch(rhs):
        w = int(m[2])
        return z.If(value(env, m[1], 1) == 1, value(env, m[3], w), value(env, m[4], w))
    if m := OV.fullmatch(rhs):
        w = int(m[1])
        x, y = value(env, m[3], w), value(env, m[4], w)
        a, b = resize(x, 2 * w), resize(y, 2 * w)
        s = a + b if m[2] == "add" else a * b
        low = x + y if m[2] == "add" else x * y
        return low, bit(z.LShR(s, w) != 0)
    if m := ADC.fullmatch(rhs):
        s = (
            resize(value(env, m[2], 64), 65)
            + resize(value(env, m[3], 64), 65)
            + resize(bit(value(env, m[1], 8) != 0), 65)
        )
        return resize(z.LShR(s, 64), 8), resize(s, 64)
    if m := EXTRACT.fullmatch(rhs):
        require(isinstance(env.get(m[1]), tuple))
        return env[m[1]][int(m[2])]
    raise Reject("unmodelled instruction")


def split(body, store):
    """([(name or None, instruction)], terminator lines).  `store` matches the stores allowed."""
    rows = [clean(s) for s in body.splitlines() if s.strip() and not s.lstrip().startswith(";")]
    ops = []
    for pos, row in enumerate(rows):
        if m := ASSIGN.fullmatch(row):
            ops.append(m.groups())
        elif store.fullmatch(row):
            ops.append((None, row))
        else:
            return ops, rows[pos:]
    raise Reject("missing terminator")


def basic_blocks(body):
    """({label: text}, {name: instruction}) of a function body, or None if it cannot be edited."""
    body = re.sub(r"^  uselistorder .*\n", "", body, flags=re.M)
    marks = list(LABEL.finditer(body))
    if marks and marks[0].start():
        # Disassembled bitcode often drops local names. LLVM numbers the implicit
        # entry block immediately before its first result.
        first = re.search(r"^  %(\d+) = |^(\d+):", body, re.M)
        if not first or int(first[1] or first[2]) < 1:
            return None
        body = f"{int(first[1] or first[2]) - 1}:\n" + body
        marks = list(LABEL.finditer(body))
    if not marks or marks[0].start() or "blockaddress(" in body:
        return None
    ends = [m.start() for m in marks[1:]] + [len(body)]
    blocks = {m[1]: body[m.end():end] for m, end in zip(marks, ends)}
    return blocks, {m[1]: clean(m[2]) for m in re.finditer(rf"^  ({V}) = (.*)$", body, re.M)}


def declarations(text, decls):
    """LLVM disallows a second declaration even when the types agree."""
    return "\n".join(
        d
        for name, d in decls.items()
        if not re.search(r"^declare [^\n]*@" + re.escape(name) + r"\(", text, re.M)
    )


def phis(ops, latch):
    result = {}
    while ops and (m := PHI.fullmatch(ops[0][1])):
        name, _ = ops.pop(0)
        ty, x, a, y, b = m.groups()
        if a == latch:
            x, a, y, b = y, b, x, a
        require(a != latch and b == latch)
        result[name] = (ty, x, y, a)
    require(len({a for _, _, _, a in result.values()}) == 1)
    return result, next(iter(result.values()))[3]


def bound(ops, br, h):
    cond, t, f = br
    require((h == t) != (h == f))
    require(ops and ops[-1][0] == cond)
    m = CMP.fullmatch(ops.pop()[1])
    require(m and m[1] == ("ne" if h == t else "eq"))
    return m[2], m[3], m[4], f if h == t else t


def inc(rhs, iv, step):
    m = ARITH.fullmatch(rhs)
    return m and m.groups()[:2] == ("add", "64") and m[3] == iv and m[4] == str(step)


def lut_data(text):
    """{name: (element bits, values)} of the module's constant tables.  A malformed one is no table."""
    result = {}
    for m in CONSTANT.finditer(text):
        size, w, raw = int(m[2]), int(m[3]), m[4]
        if w == 8 and (literal := re.match(r'c"([^"]*)"', raw)):
            vals = list(constant(literal[1], size) or ())
        elif raw.startswith("["):
            items = raw[1:].split("]")[0].split(", ")
            if not all(re.fullmatch(rf"i{w} (?:true|false|-?\d+)", s) for s in items):
                continue
            vals = [bv(x.split()[1], w).as_long() for x in items]
        else:
            continue
        if len(vals) == size:
            result[m[1]] = (w, vals)
    return result


def table(idx, vals, w):
    # A single constant bitvector avoids arrays and quantified axioms.
    packed = sum(v << (w * i) for i, v in enumerate(vals))
    bits = len(vals) * w
    return resize(z.LShR(bv(packed, bits), resize(idx, bits) * w), w)


class Edit:
    """A guarded fast path beside the loop at `h`, spliced into the function by `apply`."""

    def __init__(self, blocks, h, pre, prefix):
        self.blocks, self.h, self.pre = blocks, h, pre
        self.prefix = prefix
        self.guard = self.prefix + "guard"
        self.fast = self.prefix + "fast"
        self.before = []
        self.after = []
        self.changes = {}
        self.proofs = []
        self.guards = []

    def emit(self, op, fast=False):
        name = "%" + self.prefix + str(len(self.before) + len(self.after))
        (self.after if fast else self.before).append(f"  {name} = {op}\n")
        return name

    def check(self, op):
        self.guards.append(self.emit(op))

    def split_edge(self, entry):
        # Split only a unique ordinary branch edge. The old preheader may
        # still branch elsewhere, e.g. to a zero-length or short epilogue.
        lines = self.blocks[self.pre].splitlines(True)
        j = max(i for i, l in enumerate(lines) if l.strip() and not l.startswith(";"))
        edge = rf"label %{re.escape(self.h)}(?![-\w$.])"
        require(
            clean(lines[j]).startswith("br ") and len(re.findall(edge, lines[j])) == 1
        )
        lines[j] = re.sub(edge, "label %" + entry, lines[j])
        self.blocks[self.pre] = "".join(lines)

    def apply(self):
        self.split_edge(self.guard)
        ok = self.guards[0]
        for cond in self.guards[1:]:
            ok = self.emit(f"and i1 {ok}, {cond}")
        self.blocks[self.guard] = (
            "".join(self.before)
            + f"  br i1 {ok}, label %{self.fast}, label %{self.h}\n"
        )
        self.blocks[self.fast] = "".join(self.after) + f"  br label %{self.dest}\n"
        self.blocks.update(self.changes)

    def header(self, extra=None):
        def incoming(m):
            name = m[1]
            s = m[0].replace(f", %{self.pre} ]", f", %{self.guard} ]")
            if extra:
                s += f", [ {extra[name]}, %{self.fast} ]"
            return s

        self.changes[self.h] = re.sub(
            rf"^  ({V}) = phi [^\n]*?\], \[ [^\]]+\]",
            incoming,
            self.blocks[self.h],
            flags=re.M,
        )

    def merge(self, exit, results, local):
        # Live-outs are limited to the proved recurrence and final IV.
        # Rename only outside the original loop, keeping unnamed SSA numbers.
        self.dest = self.prefix + "merge"
        join = ""
        renames = {}
        for old, (ty, new) in results.items():
            name = "%" + self.prefix + "out" + str(len(renames))
            renames[old] = name
            join += (
                f"  {name} = phi {ty} [ {old}, %{self.h} ], [ {new}, %{self.fast} ]\n"
            )
        for label, body in self.blocks.items():
            if label == self.h:
                continue
            used = names(body) & local
            require(used <= results.keys(), "unexpected live-out")
            if used:
                # LLVM inline assembly may itself contain %N tokens.
                body = re.sub(
                    r'"[^"\n]*"|' + V, lambda m: renames.get(m[0], m[0]), body
                )
            if label == exit:
                body = re.sub(rf", %{re.escape(self.h)} \]", f", %{self.dest} ]", body)
            if body != self.blocks[label]:
                self.changes[label] = body
        require(self.pre not in self.changes)
        self.header()
        self.changes[self.h] = re.sub(
            rf"label %{re.escape(exit)}(?![-\w$.])",
            "label %" + self.dest,
            self.changes[self.h],
        )
        self.changes[self.dest] = join + f"  br label %{exit}\n"

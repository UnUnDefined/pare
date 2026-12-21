"""LLVM-23 IR lifter, validator and guarded rewriter for the two codec loop families.

    (new_text, sites, kernels, rejected) = rewrite(ir_text)

the contract of `pare_x86_math_synth.ir_rewrite.rewrite`.  A site is a loop of one
basic block.  It is lifted into SMT terms as a function of the iteration number
`k`, classified, and replaced on a guarded fast path only when every obligation
below is `unsat` in both Bitwuzla and Z3 (`smt_verify.decide`, a child process).
The original loop is kept and runs whenever the run-time guard fails.

What a site must be, exactly:

  * one block that branches to itself or to one exit; one predecessor outside;
  * every instruction is on a short whitelist: phi, integer arithmetic, byte
    `getelementptr`, non-volatile non-atomic `load i8` / `store i8`, the CRC table
    load, `icmp`, the terminator.  One unknown line rejects the loop;
  * every phi but the CRC accumulator advances by a constant per iteration;
  * the j-th byte access of iteration k is at `first + m*k + j`, m accesses per
    iteration (m > 1 is LLVM's unrolling).  Proved, so a stride-2 or a `[4 x i8]`
    element loop is not a site;
  * the trip count has a closed form N under a guard G, proved for all k:
    iterations 0..N-2 continue and iteration N-1 leaves.

Family A (copy): accesses alternate load, store of that load.  With the source
below the destination, `dst - src` bytes apart, that is the sequential match
copy, which is what `__pare_co_lz77_copy` is proved to compute.  Guard:
`src < dst` as addresses (so dist >= 1 and nothing wraps), and a run long enough
to pay: 64 bytes, or 32 when the distance is at most 4.

Family B (fused CRC-32): additionally one `i32` phi whose update is proved equal
to m table-driven byte steps over the bytes of this iteration, in order, with

  * the table an `internal`/`private` `constant` of 256 words read at offset 0
    with a proved index below 256, whose 256 entries are a CRC-32 table for a
    polynomial extracted from them (no polynomial appears in this file);
  * nothing that depends on the accumulator reaching a store, an address, the
    branch or another phi, and only its final value live after the loop.

  B1  load, store, step: the copy is done by the match-copy kernel or `memmove`,
      then the CRC kernel runs over the destination.  Every destination byte is
      stored once, so after the loop it still holds the byte the step consumed,
      whether or not source and destination overlap.
  B2  store of an invariant byte, step: `memset`, then the CRC kernel.
  B2' step with an invariant byte and no store, which is what LLVM 23 leaves of
      B2 after it hoists the `memset` itself.  The CRC kernel runs over that
      `memset`'s buffer when the `memset` reaches the loop through straight-line
      code that stores nothing, writes the same byte and is proved long enough.

Poison-generating flags are ignored and values computed with wrap-around: an
execution in which a flag is violated has undefined behaviour in the original.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import re
import struct
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import z3 as z

from pare_x86_math_synth.ir_lifter import parse_llvm_cstr, verify_crc_table_entries
from pare_x86_math_synth.proof import Crc32Spec

from .lz77_synth import SYMBOL_AVX2, SYMBOL_SSE
from .x86sem import Reject, conj, disj, require

NAME = r"[-a-zA-Z$._0-9]+"
LOCAL = "%" + NAME
TOKEN = rf"(?:[%@]{NAME}|-?\d+|true|false)"
_META = re.compile(r"(?:, ![-a-zA-Z_.0-9]+ ![0-9]+)+\s*$")

_PHI = re.compile(rf"({LOCAL}) = phi (i64|i32|ptr) \[ ({TOKEN}), %({NAME}) \], "
                  rf"\[ ({TOKEN}), %({NAME}) \]")
_BIN = re.compile(rf"({LOCAL}) = (add|sub|mul|and|or|xor|shl|lshr) "
                  rf"((?:nuw |nsw |exact |disjoint )*)(i64|i32|i8) ({TOKEN}), ({TOKEN})")
_CAST = re.compile(rf"({LOCAL}) = (zext|trunc) ((?:nneg |nuw |nsw )*)(i64|i32|i8) ({TOKEN}) "
                   rf"to (i64|i32|i8)")
_GEP = re.compile(rf"({LOCAL}) = getelementptr ((?:inbounds |nuw |nusw )*)"
                  rf"(i8|i32|\[4 x i8\]), ptr ({TOKEN}), i64 ({TOKEN})")
_LOAD = re.compile(rf"({LOCAL}) = load (i8|i32), ptr ({TOKEN}), align (\d+)")
_STORE = re.compile(rf"store i8 ({TOKEN}), ptr ({TOKEN}), align \d+")
_ICMP = re.compile(rf"({LOCAL}) = icmp (?:samesign )?(eq|ne|ult|ule|ugt|uge|slt|sle|sgt|sge) "
                   rf"(i64|i32|ptr) ({TOKEN}), ({TOKEN})")
_BR = re.compile(rf"br i1 ({LOCAL}), label %({NAME}), label %({NAME})")
# Lines with no effect on what the loop computes.  An `assume` that is false makes
# the original undefined, so not carrying it over can only add behaviours it had.
_IGNORED = re.compile(r"(?:tail )?call void @llvm\.experimental\.noalias\.scope\.decl\(metadata "
                      r"![0-9]+\)|#dbg_[a-z]+\(.*\)"
                      rf"|(?:tail )?call void @llvm\.assume\(i1 (?:true|{LOCAL})\)"
                      r"(?: \[ [^\]\n]* \])?")
_MEMSET = re.compile(rf"(?:tail )?call void @llvm\.memset\.p0\.i64\(ptr (?:[a-z0-9() ]+ )?"
                     rf"({TOKEN}), i8 ({TOKEN}), i64 ({TOKEN}), i1 false\)")
_PURE = (_BIN, _CAST, _GEP, _ICMP)
_SAFE_CALL = re.compile(r"(?:tail )?call (?:[a-z0-9() ]+ )?(?:void|i64|i32|i8|i1) "
                        r"@llvm\.(?:assume|umin|umax|smin|smax|usub\.sat|uadd\.sat|"
                        r"experimental\.noalias\.scope\.decl)\.?")
_FUNCTION = re.compile(r"^(define [^\n]*\{\n)(.*?)^\}", re.M | re.S)
_LABEL = re.compile(rf"^({NAME}):[^\n]*\n", re.M)
_BITS = {"i1": 1, "i8": 8, "i32": 32, "i64": 64, "ptr": 64}

# Where the fast path starts to pay, measured against LLVM 23's own unrolled byte
# loop (docs/iter15_t4_codec_opt_report.md, section 6): from 64 bytes at any
# distance, and from 32 bytes when the distance is at most 4, where the byte loop
# is held back by store-to-load forwarding.  Below that the original loop runs.
MIN_COPY_BYTES = 64
MIN_COPY_NEAR_BYTES = 32
NEAR_DISTANCE = 4
MIN_CRC_BYTES = 32
MAX_TRIPS = 1 << 56
MAX_UNROLL = 64


def clean(line: str) -> str:
    return _META.sub("", line.strip())


def bv(value: int, bits: int) -> z.BitVecNumRef:
    return z.BitVecVal(value & ((1 << bits) - 1), bits)


# ---------------------------------------------------------------------------
# Module facts: target, features, CRC tables
# ---------------------------------------------------------------------------

# prerequisite -> dependants, in an order where a prerequisite comes first
_REQUIRES = (("sse", ()), ("sse2", ("sse",)), ("sse3", ("sse2",)), ("ssse3", ("sse3",)),
             ("sse4.1", ("ssse3",)), ("sse4.2", ("sse4.1",)), ("avx", ("sse4.2",)),
             ("avx2", ("avx",)), ("pclmul", ("sse2",)), ("vpclmulqdq", ("avx", "pclmul")))


def enabled_features(raw: str) -> set:
    """Features switched on, closed under prerequisites.  An explicit `-f` wins,
    and switches off everything that needs `f`."""
    on, off = set(), set()
    for token in raw.split(","):
        token = token.strip()
        if token[:1] in "+-" and token[1:]:
            name = "pclmul" if token[1:] == "pclmulqdq" else token[1:]
            (on if token[0] == "+" else off).add(name)
    for name, needs in _REQUIRES:
        if off.intersection(needs):
            off.add(name)
    on -= off
    for name, needs in reversed(_REQUIRES):
        if name in on:
            on.update(needs)
    return on - off


def supported_module(text: str) -> bool:
    if 'target triple = "x86_64-unknown-linux-gnu"' not in text:
        return False
    layouts = re.findall(r'^target\s+datalayout\s*=\s*"([^"]*)"', text, re.M)
    if len(layouts) != 1:
        return False
    for part in layouts[0].split("-"):
        if part == "E":
            return False
        m = re.fullmatch(r"p0?:(\d+):\d+(?::\d+)?(?::(\d+))?", part)
        if m and (m[1] != "64" or m[2] not in (None, "64")):
            return False
        m = re.fullmatch(r"i(8|32|64):(\d+)(?::\d+)?", part)
        if m and int(m[2]) > int(m[1]):
            return False
    return True


@dataclass(frozen=True)
class CrcTable:
    symbol: str
    poly: int
    reflected: bool
    entries: Tuple[int, ...]


_TABLE_DEF = (rf"^(@{NAME}) = (?:private|internal) (?:unnamed_addr |local_unnamed_addr )?"
              r"constant ")
_TABLE_BYTES = re.compile(_TABLE_DEF + r'\[(\d+) x i8\] c"([^"\n]*)"', re.M)
_TABLE_WORDS = re.compile(_TABLE_DEF + r"\[256 x i32\] \[([^\]\n]*)\]", re.M)


def crc_tables(text: str) -> Dict[str, CrcTable]:
    """Constant, non-interposable CRC-32 tables whose first 256 words verify.

    `private` or `internal` and `constant`: no other object can replace or write
    it.  A `static mut`, a `weak` definition or a table inside a larger aggregate
    does not match, by construction of the pattern.
    """
    found: Dict[str, CrcTable] = {}
    for m in _TABLE_BYTES.finditer(text):
        size = int(m[2])
        if size < 1024 or size % 1024:
            continue
        raw = parse_llvm_cstr(m[3])
        if len(raw) != size:
            continue
        entries = struct.unpack_from("<256I", raw, 0)
        kind = verify_crc_table_entries(entries, 32)
        if kind:
            found[m[1]] = CrcTable(m[1], kind[0], kind[1], tuple(entries))
    for m in _TABLE_WORDS.finditer(text):
        parts = m[2].split(",")
        if len(parts) != 256 or not all(re.fullmatch(r"\s*i32 -?\d+\s*", p) for p in parts):
            continue
        entries = tuple(int(p.split()[1]) & 0xFFFFFFFF for p in parts)
        kind = verify_crc_table_entries(entries, 32)
        if kind:
            found[m[1]] = CrcTable(m[1], kind[0], kind[1], entries)
    return found


# ---------------------------------------------------------------------------
# One loop, lifted
# ---------------------------------------------------------------------------

K = z.BitVec("k", 64)
TABLE = z.Function("T", z.BitVecSort(8), z.BitVecSort(32))


@dataclass
class Phi:
    name: str
    ty: str
    start: str
    latch: str
    step: Optional[int] = None        # None: the CRC accumulator


@dataclass
class Event:
    kind: str                         # "load" | "store"
    addr: z.BitVecRef
    token: str                        # the loaded name, or the stored operand
    pointer: str


class Loop:
    """A single-block loop as terms in the iteration number K."""

    def __init__(self, fn: "Function", header: str, tables: Dict[str, CrcTable]):
        self.fn, self.header, self.tables = fn, header, tables
        self.lines = [clean(l) for l in fn.blocks[header].splitlines()]
        self.lines = [l for l in self.lines if l and not l.startswith(";")
                      and not _IGNORED.fullmatch(l)]
        self.values: Dict[str, z.BitVecRef] = {}
        self.types: Dict[str, str] = {}
        self.defs: Dict[str, str] = {}          # name -> cleaned defining line, in this block
        self.phis: Dict[str, Phi] = {}
        self.events: List[Event] = []
        self.table_reads: List[Tuple[str, z.BitVecRef]] = []
        self.table: Optional[CrcTable] = None
        self.symbols: Dict[str, z.BitVecRef] = {}
        self.obligations: List[Tuple[str, z.BoolRef]] = []
        self._expanding: set = set()
        self._parse()

    # -- operands ----------------------------------------------------------
    def symbol(self, token: str, ty: str) -> z.BitVecRef:
        key = f"{ty}:{token}"
        if key not in self.symbols:
            self.symbols[key] = z.BitVec(f"s{len(self.symbols)}_{ty}", _BITS[ty])
        return self.symbols[key]

    def value(self, token: str, ty: str) -> z.BitVecRef:
        bits = _BITS[ty]
        if re.fullmatch(r"-?\d+", token):
            require(ty != "ptr", "integer literal as a pointer")
            return bv(int(token), bits)
        if token in ("true", "false"):
            require(ty == "i1", "boolean literal")
            return bv(token == "true", 1)
        if token in self.values:
            require(self.types[token] == ty, f"type of {token}")
            return self.values[token]
        require(token not in self.defs, f"use of {token} before its definition")
        return self.invariant(token, ty)

    def invariant(self, token: str, ty: str) -> z.BitVecRef:
        """A value defined outside the loop: its definition, unfolded a few levels."""
        key = f"{ty}:{token}"
        if key in self.symbols:
            return self.symbols[key]
        line = self.fn.defs.get(token)
        if token.startswith("%") and line and token not in self._expanding \
                and len(self._expanding) < 8:
            self._expanding.add(token)
            try:
                term = self._pure(line, self.invariant)
            finally:
                self._expanding.discard(token)
            if term is not None and term[1] == ty:
                self.symbols[key] = term[0]
                return term[0]
        return self.symbol(token, ty)

    def _pure(self, line: str, value: Callable) -> Optional[Tuple[z.BitVecRef, str]]:
        """Term and type of a side-effect-free integer instruction, else None."""
        if m := _BIN.fullmatch(line):
            _, op, _, ty, a, b = m.groups()
            x, y = value(a, ty), value(b, ty)
            bits = _BITS[ty]
            if op in ("shl", "lshr"):
                # A shift by the width or more is poison.
                y = y & bv(bits - 1, bits) if not z.is_bv_value(y) else y
            term = {"add": x + y, "sub": x - y, "mul": x * y, "and": x & y, "or": x | y,
                    "xor": x ^ y, "shl": x << y, "lshr": z.LShR(x, y)}[op]
            return term, ty
        if m := _CAST.fullmatch(line):
            _, op, _, src, a, dst = m.groups()
            x = value(a, src)
            if op == "zext":
                require(_BITS[dst] > _BITS[src], "zext width")
                return z.ZeroExt(_BITS[dst] - _BITS[src], x), dst
            require(_BITS[dst] < _BITS[src], "trunc width")
            return z.Extract(_BITS[dst] - 1, 0, x), dst
        if m := _GEP.fullmatch(line):
            _, _, elem, base, index = m.groups()
            scale = 1 if elem == "i8" else 4
            return value(base, "ptr") + bv(scale, 64) * value(index, "i64"), "ptr"
        if m := _ICMP.fullmatch(line):
            _, pred, ty, a, b = m.groups()
            return z.If(compare(pred, value(a, ty), value(b, ty)), bv(1, 1), bv(0, 1)), "i1"
        return None

    # -- the block ---------------------------------------------------------
    def _parse(self) -> None:
        fn, h = self.fn, self.header
        require(len(self.lines) >= 3, "empty loop")
        br = _BR.fullmatch(self.lines[-1])
        require(br is not None, "terminator is not a two-way branch")
        self.cond, on_true, on_false = br.groups()
        require((on_true == h) != (on_false == h), "not a self-loop with one exit")
        self.exit = on_false if on_true == h else on_true
        self.continue_on_true = on_true == h
        body = self.lines[:-1]
        outside = [p for p in fn.preds[h] if p != h]
        require(len(outside) == 1 and h in fn.preds[h], "loop needs one outside predecessor")
        self.pre = outside[0]
        for line in body:
            m = re.match(rf"({LOCAL}) = ", line)
            if m:
                require(m[1] not in self.defs, "name defined twice")
                self.defs[m[1]] = line
        index = 0
        while index < len(body) and (m := _PHI.fullmatch(body[index])):
            name, ty, v1, b1, v2, b2 = m.groups()
            if b1 == h:
                v1, b1, v2, b2 = v2, b2, v1, b1
            require(b1 == self.pre and b2 == h, "phi predecessors")
            self.phis[name] = Phi(name, ty, v1, v2)
            index += 1
        require(bool(self.phis), "loop without a phi")
        require(not any(l.split(" = ")[-1].startswith("phi ") for l in body[index:]),
                "phi form outside the whitelist")
        accumulators = []
        for phi in self.phis.values():
            phi.step = self._step(phi)
            bits = _BITS[phi.ty]
            self.types[phi.name] = phi.ty
            if phi.step is None:
                require(phi.ty == "i32", "phi that is neither a counter nor a 32-bit accumulator")
                accumulators.append(phi.name)
                self.values[phi.name] = z.BitVec("crc", 32)
            else:
                start = self.value(phi.start, phi.ty)
                count = K if bits == 64 else z.Extract(bits - 1, 0, K)
                self.values[phi.name] = start + bv(phi.step, bits) * count
        require(len(accumulators) <= 1, "more than one accumulator")
        self.acc = accumulators[0] if accumulators else None
        for line in body[index:]:
            self._instruction(line)
        require(self.cond in self.values and self.types[self.cond] == "i1",
                "branch condition is not computed in the loop")

    def _step(self, phi: Phi) -> Optional[int]:
        line = self.defs.get(phi.latch, "")
        if phi.ty == "ptr":
            m = _GEP.fullmatch(line)
            if m and m[3] == "i8" and m[4] == phi.name and re.fullmatch(r"-?\d+", m[5]):
                return int(m[5])
            raise Reject("pointer phi does not advance by a constant number of bytes")
        m = _BIN.fullmatch(line)
        if m and m[2] in ("add", "sub") and m[4] == phi.ty and m[5] == phi.name \
                and re.fullmatch(r"-?\d+", m[6]):
            return int(m[6]) if m[2] == "add" else -int(m[6])
        return None

    def _instruction(self, line: str) -> None:
        if m := _LOAD.fullmatch(line):
            name, ty, pointer, _ = m.groups()
            gep = _GEP.fullmatch(self.defs.get(pointer, ""))
            if ty == "i32":
                require(gep is not None and gep[4] in self.tables and gep[3] != "i8",
                        "32-bit load that is not a CRC table read")
                require(self.table in (None, self.tables[gep[4]]), "two CRC tables in one loop")
                self.table = self.tables[gep[4]]
                index = self.value(gep[5], "i64")
                self.table_reads.append((name, index))
                self.values[name] = TABLE(z.Extract(7, 0, index))
                self.types[name] = "i32"
                return
            addr = self.value(pointer, "ptr")
            self.values[name] = z.BitVec(f"byte{len(self.events)}", 8)
            self.types[name] = "i8"
            self.events.append(Event("load", addr, name, pointer))
            return
        if m := _STORE.fullmatch(line):
            value, pointer = m.groups()
            self.value(value, "i8")
            self.events.append(Event("store", self.value(pointer, "ptr"), value, pointer))
            return
        if _GEP.fullmatch(line) and _GEP.fullmatch(line)[4].startswith("@"):
            m = _GEP.fullmatch(line)
            require(m[4] in self.tables and m[3] != "i8", "address into a global")
            self.values[m[1]] = self.symbol(m[4], "ptr") + bv(4, 64) * self.value(m[5], "i64")
            self.types[m[1]] = "ptr"
            return
        if _GEP.fullmatch(line):
            require(_GEP.fullmatch(line)[3] == "i8", "getelementptr stride is not one byte")
        term = self._pure(line, self.value)
        require(term is not None, "instruction outside the whitelist: " + line.split(" = ")[-1][:24])
        name = line.split(" = ")[0]
        self.values[name], self.types[name] = term

    # -- uses --------------------------------------------------------------
    def operands(self, line: str) -> List[str]:
        rhs = line.split(" = ", 1)[-1]
        return [t for t in re.findall(LOCAL, rhs) if t in self.defs]

    def depends_on(self, root: str) -> set:
        """Names of this block computed, directly or not, from `root`."""
        tainted = {root}
        for name, line in self.defs.items():
            if name not in self.phis and tainted.intersection(self.operands(line)):
                tainted.add(name)
        return tainted

    def live_out(self) -> List[str]:
        return [name for name in self.defs if self.fn.used_outside(name, self.header)]


def compare(pred: str, a, b) -> z.BoolRef:
    return {"eq": a == b, "ne": a != b, "ult": z.ULT(a, b), "ule": z.ULE(a, b),
            "ugt": z.UGT(a, b), "uge": z.UGE(a, b), "slt": a < b, "sle": a <= b,
            "sgt": a > b, "sge": a >= b}[pred]


def at(term, k: int):
    return z.substitute(term, (K, bv(k, 64)))


def holds(claim: z.BoolRef, budget_ms: int = 2000) -> bool:
    """In-process hint only.  Whatever is accepted on it is re-proved by both solvers."""
    solver = z.Solver()
    solver.set(timeout=budget_ms)
    solver.add(z.Not(claim))
    return solver.check() == z.unsat


# ---------------------------------------------------------------------------
# Functions and text surgery
# ---------------------------------------------------------------------------


class Function:
    def __init__(self, header: str, body: str, attrs: Dict[str, str]):
        self.header, self.attrs = header, attrs
        body = re.sub(r"^  uselistorder[^\n]*\n", "", body, flags=re.M)
        marks = list(_LABEL.finditer(body))
        require(bool(marks), "function has no labelled blocks")
        if marks[0].start() != 0:
            # Saved bitcode omits the entry label. LLVM numbers it just
            # before the first unnamed instruction result or block.
            slot = re.search(r"^(?:  %(\d+) = |(\d+):)", body, re.M)
            require(slot is not None, "unknown implicit entry slot")
            number = int(slot[1] or slot[2])
            require(number > 0, "invalid implicit entry slot")
            body = f"{number - 1}:\n" + body
            marks = list(_LABEL.finditer(body))
        self.label_lines: Dict[str, str] = {}
        self.blocks: Dict[str, str] = {}
        for i, m in enumerate(marks):
            end = marks[i + 1].start() if i + 1 < len(marks) else len(body)
            require(m[1] not in self.blocks, "duplicate label")
            self.label_lines[m[1]] = m[0]
            self.blocks[m[1]] = body[m.end():end]
        self.entry = marks[0][1]
        self.preds: Dict[str, List[str]] = {label: [] for label in self.blocks}
        self.defs: Dict[str, str] = {}
        for label, text in self.blocks.items():
            for target in re.findall(rf"label %({NAME})", text):
                if target in self.preds and label not in self.preds[target]:
                    self.preds[target].append(label)
            for m in re.finditer(rf"^  ({LOCAL}) = ([^\n]*)$", text, re.M):
                self.defs[m[1]] = clean(m[0])
        self.new_blocks: List[Tuple[str, str]] = []
        self.renames: Dict[str, str] = {}     # live-out of a replaced loop -> its merge phi
        # `tail` promises that the callee touches none of this function's stack
        # objects.  That is certain only when the function has none.
        self.tail = "" if (re.search(r"\balloca\b", body) or re.search(
            r"\b(?:byval|inalloca|preallocated)\b", header)) else "tail "

    def terminator(self, label: str) -> Tuple[int, List[str]]:
        lines = self.blocks[label].splitlines(True)
        last = max(i for i, l in enumerate(lines)
                   if l.strip() and not l.lstrip().startswith((";", "#dbg_")))
        return last, lines

    def used_outside(self, name: str, block: str) -> bool:
        pattern = re.compile(re.escape(name) + r"(?![-a-zA-Z$._0-9])")
        return any(pattern.search(text) for label, text in self.blocks.items() if label != block)

    def features(self) -> Optional[set]:
        """None when a kernel call would be wrong whatever the features say."""
        tail = self.header[self.header.rindex(")"):]
        groups = re.findall(r"#(\d+)", tail)
        if len(groups) != 1 or '"target-features"' in self.header:
            return None
        attrs = self.attrs.get(groups[0], "")
        banned = ("naked", "noimplicitfloat", "sanitize_", '"use-soft-float"="true"',
                  "null_pointer_is_valid", "strictfp", "presplitcoroutine")
        if any(word in attrs or word in self.header for word in banned):
            return None
        strings = re.findall(r'"target-features"="([^"]*)"', attrs)
        if len(strings) != 1:
            return None
        on = enabled_features(strings[0])
        return None if "soft-float" in strings[0].replace("-soft-float", "") else on

    def text(self) -> str:
        out = [self.header]
        for label, body in self.blocks.items():
            out.append(self.label_lines[label] + body)
        for label, body in self.new_blocks:
            out.append(f"{label}:\n{body}")
        return "".join(out) + "}"


class Emitter:
    """New instructions for one site, with names no rustc output uses."""

    def __init__(self, site: int):
        self.prefix = f"co.{site}."
        self.lines: List[str] = []
        self.count = 0

    def op(self, text: str) -> str:
        self.count += 1
        name = f"%{self.prefix}v{self.count}"
        self.lines.append(f"  {name} = {text}\n")
        return name

    def do(self, text: str) -> None:
        self.lines.append(f"  {text}\n")

    def take(self) -> str:
        text, self.lines = "".join(self.lines), []
        return text


# ---------------------------------------------------------------------------
# A site: the proof obligations and the replacement
# ---------------------------------------------------------------------------


@dataclass
class Site:
    family: str
    header: str
    unroll: int
    obligations: List[Tuple[str, z.BoolRef]]
    kernels: Dict[str, object]
    declarations: Dict[str, str]
    apply: Callable[[], None]
    info: Dict[str, object] = field(default_factory=dict)


class Planner:
    def __init__(self, fn: Function, loop: Loop, number: int, features: set, module: "Module"):
        self.fn, self.loop, self.number, self.features, self.module = fn, loop, number, features, module
        self.emit = Emitter(number)
        self.obligations: List[Tuple[str, z.BoolRef]] = []
        self.guards: List[str] = []
        self.kernels: Dict[str, object] = {}
        self.declarations: Dict[str, str] = {}
        self.first: Dict[str, str] = {}
        self.last: Dict[str, str] = {}

    def prove(self, what: str, claim: z.BoolRef) -> None:
        require(holds(claim), what)
        self.obligations.append((f"site{self.number}/{what}", z.Not(claim)))

    # -- values at the first and the last iteration ---------------------
    def materialize(self, token: str, last: bool) -> str:
        loop = self.loop
        if token not in loop.defs:
            return token
        memo = self.last if last else self.first
        if token in memo:
            return memo[token]
        if token in loop.phis:
            phi = loop.phis[token]
            require(phi.step is not None, "accumulator has no closed form")
            if not last:
                name = phi.start
            elif phi.ty == "ptr":
                name = self.emit.op(f"getelementptr i8, ptr {phi.start}, i64 "
                                    + self.emit.op(f"mul i64 {self.trips_minus_1}, {phi.step}"))
            else:
                count = self.trips_minus_1 if phi.ty == "i64" else self.emit.op(
                    f"trunc i64 {self.trips_minus_1} to {phi.ty}")
                name = self.emit.op(f"add {phi.ty} {phi.start}, "
                                    + self.emit.op(f"mul {phi.ty} {count}, {phi.step}"))
        else:
            line = loop.defs[token]
            require(any(p.fullmatch(line) for p in _PURE), "value has no closed form")
            require(not (_GEP.fullmatch(line) and _GEP.fullmatch(line)[4].startswith("@")),
                    "table address")
            rhs = line.split(" = ", 1)[1]
            # Flags may not hold for the cloned value; drop them.
            rhs = re.sub(r"\b(?:nuw|nsw|exact|disjoint|nneg|inbounds|nusw|samesign) ", "", rhs)
            rhs = re.sub(LOCAL + r"(?![-a-zA-Z$._0-9])",
                         lambda m: self.materialize(m[0], last) if m[0] in loop.defs else m[0], rhs)
            name = self.emit.op(rhs)
        memo[token] = name
        return name

    # -- trip count -------------------------------------------------------
    def trip_count(self) -> None:
        """Emit N (i64) and its guard; prove that the loop runs exactly N times."""
        loop = self.loop
        m = _ICMP.fullmatch(loop.defs[loop.cond])
        require(m is not None, "exit test is not a comparison")
        _, pred, ty, a, b = m.groups()
        bits = _BITS[ty]
        x, y = loop.value(a, ty), loop.value(b, ty)
        test = compare(pred, x, y)
        cont = test if loop.continue_on_true else z.Not(test)
        x0, y0 = at(x, 0), at(y, 0)
        delta = z.simplify(at(x - y, 1) - at(x - y, 0))
        require(z.is_bv_value(delta), "exit test is not linear in the iteration number")
        stride = delta.as_signed_long()
        equality = (pred == "eq") != loop.continue_on_true and pred in ("eq", "ne")
        plans = []
        if equality:
            size = abs(stride)
            require(size and size & (size - 1) == 0, "exit stride is not a power of two")
            shift = size.bit_length() - 1
            gap = (y0 - x0) if stride > 0 else (x0 - y0)
            low = gap & bv(size - 1, bits)
            plans.append((z.LShR(gap, bv(shift, bits)) + bv(1, bits), low == bv(0, bits),
                          ("gap", stride > 0, shift, 1)))
        elif pred not in ("eq", "ne"):
            require(abs(stride) == 1, "inequality exit with a stride other than one")
            for forward in (True, False):
                for extra in (1, 2, 0):
                    gap = (y0 - x0) if forward else (x0 - y0)
                    plans.append((gap + bv(extra, bits), at(cont, 0), ("first", forward, 0, extra)))
        # First the plans whose last iteration provably leaves.  Failing that, a
        # plan that tests at run time that iteration N-1 leaves, and proves the rest.
        chosen = None
        for tested in (False, True):
            for count, guard, recipe in plans:
                n = count if bits == 64 else z.ZeroExt(64 - bits, count)
                leaves = z.Not(z.substitute(cont, (K, n - bv(1, 64))))
                bound = conj(guard, z.ULE(bv(1, 64), n), z.ULE(n, bv(MAX_TRIPS, 64)))
                if tested:
                    bound = conj(bound, leaves)
                early = z.Implies(conj(bound, z.ULT(K, n - bv(1, 64))), cont)
                final = z.Implies(bound, leaves)
                if holds(early) and holds(final):
                    chosen = (n, recipe, early, final)
                    break
            if chosen:
                break
        require(chosen is not None, "no closed-form trip count")
        self.trips_term, recipe, early, final = chosen
        self.obligations += [(f"site{self.number}/trip-early", z.Not(early)),
                             (f"site{self.number}/trip-final", z.Not(final))]
        # The same recipe, as instructions.
        emit = self.emit
        xa, ya = self.materialize(a, False), self.materialize(b, False)
        if ty == "ptr":
            xa = emit.op(f"ptrtoint ptr {xa} to i64")
            ya = emit.op(f"ptrtoint ptr {ya} to i64")
        int_ty = "i64" if bits == 64 else ty
        kind, forward, shift, extra = recipe
        gap = emit.op(f"sub {int_ty} {ya}, {xa}" if forward else f"sub {int_ty} {xa}, {ya}")
        if kind == "gap":
            if shift:
                low = emit.op(f"and {int_ty} {gap}, {(1 << shift) - 1}")
                self.guards.append(emit.op(f"icmp eq {int_ty} {low}, 0"))
                gap = emit.op(f"lshr {int_ty} {gap}, {shift}")
        else:
            first = emit.op(f"icmp {pred} {ty} {self.materialize(a, False)}, "
                            f"{self.materialize(b, False)}")
            self.guards.append(first if loop.continue_on_true else emit.op(f"xor i1 {first}, true"))
        count = emit.op(f"add {int_ty} {gap}, {extra}") if extra else gap
        self.trips = count if bits == 64 else emit.op(f"zext {int_ty} {count} to i64")
        self.trips_minus_1 = emit.op(f"add i64 {self.trips}, -1")
        self.guards.append(emit.op(f"icmp ult i64 {self.trips_minus_1}, {MAX_TRIPS}"))
        if tested:
            last = emit.op(f"icmp {pred} {ty} {self.materialize(a, True)}, "
                           f"{self.materialize(b, True)}")
            self.guards.append(emit.op(f"xor i1 {last}, true") if loop.continue_on_true else last)

    # -- byte accesses ------------------------------------------------------
    def unit_stride(self, events: List[Event], what: str) -> None:
        m = len(events)
        first = at(events[0].addr, 0)
        for j, event in enumerate(events):
            self.prove(f"{what}{j}-address",
                       event.addr == first + bv(m, 64) * K + bv(j, 64))

    def call_declared(self, symbol: str, declaration: str) -> None:
        if not re.search(r"^declare [^\n]*" + re.escape("@" + symbol) + r"\(",
                         self.module.text, re.M):
            self.declarations[symbol] = declaration

    def copy_kernel(self) -> str:
        if "avx2" in self.features:
            symbol, variant = SYMBOL_AVX2, "avx2"
        else:
            require("ssse3" in self.features, "function has neither avx2 nor ssse3")
            symbol, variant = SYMBOL_SSE, "ssse3"
        from .proof import CopySpec
        self.kernels[symbol] = CopySpec(variant)
        self.call_declared(symbol, f"declare hidden void @{symbol}(ptr captures(none), i64, i64) "
                           "nounwind nofree nosync willreturn")
        return symbol

    def crc_kernel(self, table: CrcTable) -> str:
        if {"avx2", "vpclmulqdq"} <= self.features:
            width = 128
        else:
            need = {"pclmul", "sse4.1"} if table.reflected else {"pclmul", "sse4.1", "ssse3"}
            require(need <= self.features, "function lacks the carry-less multiply features")
            width = 64
        spec = Crc32Spec(table.poly, table.reflected, width)
        self.kernels[spec.symbol] = spec
        self.call_declared(spec.symbol, f"declare hidden i32 @{spec.symbol}(i32, ptr captures(none), "
                           "i64) nounwind nofree nosync willreturn memory(argmem: read)")
        return spec.symbol

    def intrinsic(self, name: str, signature: str) -> None:
        self.call_declared(name, f"declare void @{name}({signature})")
        self.module.dropped_orders.add(name)

    # -- the accumulator ---------------------------------------------------
    def check_crc(self, bytes_in_order: List[z.BitVecRef]) -> CrcTable:
        loop = self.loop
        table = loop.table
        require(table is not None and loop.acc is not None, "no table-driven accumulator")
        require(len(loop.table_reads) == len(bytes_in_order), "steps and bytes differ in number")
        crc = loop.values[loop.acc]
        expected = crc
        for byte in bytes_in_order:
            if table.reflected:
                expected = z.LShR(expected, bv(8, 32)) ^ TABLE(z.Extract(7, 0, expected) ^ byte)
            else:
                expected = (expected << bv(8, 32)) ^ TABLE(z.Extract(31, 24, expected) ^ byte)
        latch = loop.phis[loop.acc].latch
        require(latch in loop.values and loop.types[latch] == "i32", "accumulator update")
        self.prove("crc-step", loop.values[latch] == expected)
        for i, (_, index) in enumerate(loop.table_reads):
            self.prove(f"table-index{i}", z.ULT(index, bv(256, 64)))
        # Nothing computed from the accumulator may leave the CRC computation.
        tainted = loop.depends_on(loop.acc)
        for line in loop.lines:
            uses = set(re.findall(LOCAL, line.split(" = ", 1)[-1]))
            if _STORE.fullmatch(line) or _BR.fullmatch(line):
                require(not uses & tainted, "accumulator reaches a store or the branch")
        for event in loop.events:
            require(event.pointer not in tainted and event.token not in tainted,
                    "accumulator reaches a byte access")
        require(loop.cond not in tainted, "accumulator reaches the exit test")
        for phi in loop.phis.values():
            require(phi.name == loop.acc or phi.latch not in tainted,
                    "accumulator reaches another phi")
        return table

    # -- live values after the loop -----------------------------------------
    def results(self, crc_result: Optional[str]) -> Dict[str, Tuple[str, str]]:
        loop = self.loop
        out: Dict[str, Tuple[str, str]] = {}
        tainted = loop.depends_on(loop.acc) if loop.acc else set()
        for name in loop.live_out():
            if name in tainted:
                require(crc_result is not None and name == loop.phis[loop.acc].latch,
                        "an intermediate accumulator value is live after the loop")
                out[name] = ("i32", crc_result)
            else:
                require(loop.types.get(name) in ("i64", "i32", "ptr"),
                        "a loaded byte or a flag is live after the loop")
                out[name] = (loop.types[name], self.materialize(name, True))
        return out

    # -- surgery ---------------------------------------------------------------
    def install(self, guard_body: str, fast_blocks: List[Tuple[str, str]],
                results: Dict[str, Tuple[str, str]], last_fast: str,
                fallbacks: Sequence[str]) -> None:
        """`fallbacks`: the new blocks that may branch to the original loop."""
        fn, loop, p = self.fn, self.loop, self.emit.prefix
        guard, merge = p + "guard", p + "merge"
        h, pre, exit_label = loop.header, loop.pre, loop.exit
        last, lines = fn.terminator(pre)
        edge = re.compile(rf"label %{re.escape(h)}(?![-a-zA-Z$._0-9])")
        require(lines[last].lstrip().startswith("br ") and len(edge.findall(lines[last])) == 1,
                "edge into the loop is not a plain branch")
        token = re.compile(r'"[^"\n]*"|' + LOCAL)

        def renamed(text: str, table: Dict[str, str]) -> str:
            return token.sub(lambda m: table.get(m[0], m[0]), text) if table else text

        # A value of a loop replaced earlier in this function now lives in that
        # loop's merge block; the new code of this site must name it there.
        guard_body = renamed(guard_body, fn.renames)
        fast_blocks = [(label, renamed(body, fn.renames)) for label, body in fast_blocks]
        renames, join = {}, ""
        for i, (old, (ty, new)) in enumerate(results.items()):
            renames[old] = f"%{p}out{i}"
            join += (f"  {renames[old]} = phi {ty} [ {old}, %{h} ], "
                     f"[ {fn.renames.get(new, new)}, %{last_fast} ]\n")
        changed: Dict[str, str] = {}
        for label, body in fn.blocks.items():
            if label == h:
                continue
            text = token.sub(lambda m: renames.get(m[0], m[0]), body) if renames else body
            if label == exit_label:
                text = re.sub(rf", %{re.escape(h)} \]", f", %{merge} ]", text)
            if text != body:
                changed[label] = text
        require(pre not in changed, "a value of the loop is used before the loop")
        lines[last] = edge.sub("label %" + guard, lines[last])
        changed[pre] = "".join(lines)
        head = fn.blocks[h]
        head = re.sub(rf"\[ ([^\]\n]*), %{re.escape(pre)} \]",
                      lambda m: ", ".join(f"[ {m[1]}, %{label} ]" for label in fallbacks), head)
        last_h, hlines = fn.terminator(h)
        head_lines = head.splitlines(True)
        head_lines[last_h] = re.sub(rf"label %{re.escape(exit_label)}(?![-a-zA-Z$._0-9])",
                                    "label %" + merge, head_lines[last_h])
        changed[h] = "".join(head_lines)
        fn.blocks.update(changed)
        fn.new_blocks = [(label, renamed(body, renames)) for label, body in fn.new_blocks]
        fn.renames.update(renames)
        fn.new_blocks.append((guard, guard_body))
        fn.new_blocks.extend(fast_blocks)
        fn.new_blocks.append((merge, join + f"  br label %{exit_label}\n"))

    def guard_block(self, extra: Sequence[str], fast: str) -> str:
        emit = self.emit
        conds = list(self.guards) + list(extra)
        ok = conds[0]
        for cond in conds[1:]:
            ok = emit.op(f"and i1 {ok}, {cond}")
        emit.do(f"br i1 {ok}, label %{fast}, label %{self.loop.header}")
        return emit.take()

    # -- the three shapes --------------------------------------------------------
    def plan(self) -> Site:
        loop, emit, p = self.loop, self.emit, self.emit.prefix
        loads = [e for e in loop.events if e.kind == "load"]
        stores = [e for e in loop.events if e.kind == "store"]
        steps = len(loop.table_reads)
        require(len(loop.events) <= 2 * MAX_UNROLL and steps <= MAX_UNROLL, "unroll factor")
        if loads:
            require(len(loads) == len(stores), "loads and stores differ in number")
            for j in range(len(loads)):
                load, store = loop.events[2 * j], loop.events[2 * j + 1]
                require(load.kind == "load" and store.kind == "store"
                        and store.token == load.token, "not load-then-store of the same byte")
            family = "B1" if loop.acc else "A"
            m = len(loads)
        elif stores:
            require(loop.acc is not None, "a fill without an accumulator is LLVM's own idiom")
            require(len({s.token for s in stores}) == 1 and stores[0].token not in loop.defs,
                    "stored byte is not one loop-invariant value")
            family, m = "B2", len(stores)
        else:
            require(loop.acc is not None and steps > 0, "no byte access and no accumulator")
            family, m = "B2'", steps
        require(not (family == "A" and loop.table_reads), "table read without an accumulator")
        if family != "A":
            require(steps == m, "one step per byte")
        self.trip_count()
        shift = m.bit_length() - 1
        require(m == 1 << shift, "unroll factor is not a power of two")
        total = self.trips if m == 1 else emit.op(f"shl i64 {self.trips}, {shift}")
        if loads:
            self.unit_stride(loads, "load")
        if stores:
            self.unit_stride(stores, "store")
        fast_blocks: List[Tuple[str, str]] = []
        fast = p + "fast"
        info: Dict[str, object] = dict(bytes_per_iteration=m)
        fallbacks = [p + "guard"]
        if family == "A":
            # Two steps, so that a short run pays for one comparison of its length
            # and nothing else: the distance is only looked at for a long run.
            check = p + "check"
            enough = emit.op(f"icmp uge i64 {total}, {MIN_COPY_NEAR_BYTES}")
            guard_body = self.guard_block([enough], check)
            src = self.materialize(loads[0].pointer, False)
            dst = self.materialize(stores[0].pointer, False)
            pa = emit.op(f"ptrtoint ptr {src} to i64")
            pb = emit.op(f"ptrtoint ptr {dst} to i64")
            dist = emit.op(f"sub i64 {pb}, {pa}")
            below = emit.op(f"icmp ult i64 {pa}, {pb}")
            long_run = emit.op(f"icmp uge i64 {total}, {MIN_COPY_BYTES}")
            near = emit.op(f"icmp ule i64 {dist}, {NEAR_DISTANCE}")
            worth = emit.op(f"or i1 {long_run}, {near}")
            take = emit.op(f"and i1 {below}, {worth}")
            emit.do(f"br i1 {take}, label %{fast}, label %{loop.header}")
            fast_blocks.append((check, emit.take()))
            fallbacks.append(check)
            emit.do(f"{self.fn.tail}call void @{self.copy_kernel()}(ptr {dst}, i64 {dist}, "
                    f"i64 {total})")
            results = self.results(None)
            emit.do(f"br label %{p}merge")
            fast_blocks.append((fast, emit.take()))
            last_fast = fast
        else:
            if family == "B1":
                byte_terms = [loop.values[l.token] for l in loads]
            elif family == "B2":
                byte_terms = [loop.value(stores[0].token, "i8")] * m
            else:
                fill = self.find_fill()
                byte_terms = [loop.invariant(fill[1], "i8")] * m
            table = self.check_crc(byte_terms)
            crc_symbol = self.crc_kernel(table)
            crc_in = loop.phis[loop.acc].start
            enough = emit.op(f"icmp uge i64 {total}, {MIN_CRC_BYTES}")
            if family == "B1":
                src = self.materialize(loads[0].pointer, False)
                dst = self.materialize(stores[0].pointer, False)
                pa = emit.op(f"ptrtoint ptr {src} to i64")
                pb = emit.op(f"ptrtoint ptr {dst} to i64")
                dist = emit.op(f"sub i64 {pb}, {pa}")
                below = emit.op(f"icmp ult i64 {pa}, {pb}")
                guard_body = self.guard_block([enough], fast)
                copy = self.copy_kernel()
                self.intrinsic("llvm.memmove.p0.p0.i64",
                               "ptr writeonly captures(none), ptr readonly captures(none), "
                               "i64, i1 immarg")
                emit.do(f"br i1 {below}, label %{p}match, label %{p}move")
                fast_blocks.append((fast, emit.take()))
                fast_blocks.append((p + "match", f"  call void @{copy}(ptr {dst}, i64 {dist}, "
                                    f"i64 {total})\n  br label %{p}crc\n"))
                fast_blocks.append((p + "move", f"  call void @llvm.memmove.p0.p0.i64(ptr {dst}, "
                                    f"ptr {src}, i64 {total}, i1 false)\n  br label %{p}crc\n"))
                buffer, last_fast = dst, p + "crc"
            elif family == "B2":
                dst = self.materialize(stores[0].pointer, False)
                guard_body = self.guard_block([enough], fast)
                self.intrinsic("llvm.memset.p0.i64",
                               "ptr writeonly captures(none), i8, i64, i1 immarg")
                emit.do(f"call void @llvm.memset.p0.i64(ptr {dst}, i8 {stores[0].token}, "
                        f"i64 {total}, i1 false)")
                buffer, last_fast = dst, fast
            else:
                buffer, _, length = fill
                # The fill must cover the run.  Tested, not assumed: a loop entered
                # with a count the fill did not cover must keep its own semantics.
                covered = emit.op(f"icmp ule i64 {total}, {length}")
                guard_body = self.guard_block([enough, covered], fast)
                last_fast = fast
            result = emit.op(f"{self.fn.tail}call i32 @{crc_symbol}(i32 {crc_in}, ptr {buffer}, "
                             f"i64 {total})")
            results = self.results(result)
            emit.do(f"br label %{p}merge")
            fast_blocks.append((last_fast, emit.take()))
            info.update(poly=f"{table.poly:#010x}", reflected=table.reflected, table=table.symbol)
        return Site(family=family, header=loop.header, unroll=m,
                    obligations=self.obligations, kernels=self.kernels,
                    declarations=self.declarations, info=info,
                    apply=lambda: self.install(guard_body, fast_blocks, results, last_fast,
                                               fallbacks))

    def find_fill(self) -> Tuple[str, str, str]:
        """The `memset` whose bytes this loop's steps consume: (pointer, byte, length).

        It must be the last memory write before the loop: walking back from the
        loop through blocks with one predecessor, every line is pure until the
        `memset` is met.
        """
        fn = self.fn
        label = self.loop.pre
        for _ in range(8):
            lines = [clean(l) for l in fn.blocks[label].splitlines()]
            lines = [l for l in lines if l and not l.startswith((";", "#dbg_"))]
            # An `invoke` or a `switch` may hide a write or a second way in.
            require(lines[-1].startswith("br "), "no fill reaches the loop on a single path")
            for line in reversed(lines[:-1]):
                if m := _MEMSET.fullmatch(line):
                    return m[1], m[2], m[3]
                require(any(p.fullmatch(line) for p in _PURE) or _PHI.fullmatch(line) is not None
                        or re.match(rf"{LOCAL} = phi ", line) is not None
                        or _SAFE_CALL.match(line) is not None
                        or re.fullmatch(rf"{LOCAL} = (?:select|freeze|zext|sext|trunc) [^\n]*", line)
                        is not None,
                        "memory may be written between the fill and the loop")
            require(len(fn.preds[label]) == 1, "no fill reaches the loop on a single path")
            label = fn.preds[label][0]
        raise Reject("no fill reaches the loop")


# ---------------------------------------------------------------------------
# The module
# ---------------------------------------------------------------------------


class Module:
    def __init__(self, text: str):
        self.text = text
        self.dropped_orders: set = set()


def candidate_blocks(fn: Function, tables: Dict[str, CrcTable]) -> List[str]:
    out = []
    for label, body in fn.blocks.items():
        if " = phi " not in body or f"label %{label}" not in body:
            continue
        if "store i8 " in body or any(sym in body for sym in tables):
            out.append(label)
    return out


def never_long_enough(loop: Loop, planner: Planner) -> bool:
    """A remainder loop of an unrolled loop: its trip count is a small mask."""
    for name in re.findall(LOCAL, loop.defs.get(loop.cond, "")):
        line = planner.fn.defs.get(name, "")
        m = _BIN.fullmatch(line)
        if m and m[2] == "and" and re.fullmatch(r"\d+", m[6]) and int(m[6]) < MIN_CRC_BYTES:
            return True
    return False


def rewrite(text: str, *, prove: bool = True, reserved=frozenset()) -> Tuple[
        str, List[Dict[str, object]], Dict[str, object], Counter]:
    """Rewrite every proved site.  Returns (text, sites, kernels by symbol, rejections)."""
    sites: List[Dict[str, object]] = []
    kernels: Dict[str, object] = {}
    rejected: Counter = Counter()
    if not supported_module(text) or "__pare_co_" in text or "%co." in text:
        return text, sites, kernels, rejected
    attrs = dict(re.findall(r"^attributes #(\d+) = \{ (.*) \}$", text, re.M))
    tables = crc_tables(text) if ("[256 x i32]" in text or ' x i8] c"' in text) else {}
    module = Module(text)
    planned: List[Tuple[Function, Site, str]] = []
    functions: Dict[int, Function] = {}

    for match in _FUNCTION.finditer(text):
        header, body = match.groups()
        if " = phi " not in body or ("store i8 " not in body and not tables):
            continue
        if "blockaddress(" in body or "indirectbr " in body or "callbr " in body:
            continue
        try:
            fn = Function(header, body, attrs)
        except Reject as why:
            rejected[f"function:{why}"] += 1
            continue
        features = fn.features()
        name = re.search(rf"@({NAME}|\"[^\"]*\")\(", header)
        for label in candidate_blocks(fn, tables):
            if name and (name[1], label) in reserved:
                rejected["already rewritten"] += 1
                continue
            try:
                require(features is not None, "function attributes forbid a vector call")
                loop = Loop(fn, label, tables)
                planner = Planner(fn, loop, len(planned), features, module)
                require(not never_long_enough(loop, planner), "remainder loop")
                site = planner.plan()
            except Reject as why:
                rejected[str(why)] += 1
                continue
            functions[match.start()] = fn
            planned.append((fn, site, name[1] if name else "?"))

    if not planned:
        return text, sites, kernels, rejected
    failed: set = set()
    transcript = ""
    if prove:
        from .smt_verify import decide
        queries = [q for _, site, _ in planned for q in site.obligations]
        outcome = decide(queries, stop_early=False, budget_ms=20000)
        failed = {name.split("/")[0] for name in list(outcome["failed"]) + outcome["missing"]}
        transcript = str(outcome["transcript_sha256"])
    declarations: Dict[str, str] = {}
    for index, (fn, site, name) in enumerate(planned):
        if f"site{index}" in failed:
            rejected["proof obligation not unsat in both solvers"] += 1
            continue
        try:
            site.apply()
        except Reject as why:
            rejected[f"apply:{why}"] += 1
            continue
        kernels.update(site.kernels)
        declarations.update(site.declarations)
        sites.append(dict(function=name, header=site.header, family=site.family,
                          unroll=site.unroll, symbols=sorted(site.kernels),
                          obligations=len(site.obligations), transcript_sha256=transcript,
                          **site.info))
    if not sites:
        return text, [], {}, rejected

    def replace(match: re.Match) -> str:
        fn = functions.get(match.start())
        return fn.text() if fn is not None and fn.new_blocks else match[0]

    result = _FUNCTION.sub(replace, text)
    for name in module.dropped_orders:
        result = re.sub(r"^uselistorder ptr @" + re.escape(name) + r",[^\n]*\n", "", result,
                        flags=re.M)
    result = result.rstrip("\n") + "\n\n" + "\n".join(declarations.values()) + "\n"
    return result, sites, kernels, rejected

"""One-step induction proof over arbitrary lanes and loop-carried state.

As in the leaf contracts, buffers are valid slices of the specified length,
with non-wrapping byte extents. QF_BV checks the complete relative footprint.
Distinct writable/readable ranges require static noalias or a plan guard.
"""
from collections import defaultdict

import z3 as z

from . import chunks
from .bv import Pointer, Proof, VECTORS, bv, compare, flag, lift, width
from .llvm import Reject, require
from .region import Region

ASCII = "bytes:find_first_non_ascii"
DELIM = "bytes:find_first_delim"
HAM = "bytes:hamming_u8"
SUM = "scan:prefix_sum_u32"
SEEDED = SUM + "_seeded"
SCAN = "scan:prefix_add_u8_s"
REV = "lut:iupac_revcomp_u8"
MAX = "reduce:max"
REDUCE = {"reduce:sum_u32_wrapping": 32, "reduce:sum_u64_wrapping": 64, MAX: 32}
CHECKED = {f"checked:{op}_{sign}{w}": w
           for op in ("add", "sub") for sign in "iu" for w in (32, 64)}
KEYS = {ASCII, HAM, SUM, SEEDED, REV, *REDUCE, *CHECKED,
        *(prefix + str(d) for d in range(1, 5) for prefix in (SCAN, DELIM))}
IUPAC = bytes.maketrans(b"AGCTYRWSKMDVHBNagctyrwskmdvhbn", b"TCGARYWSMKHBDVNtcgarywsmkhbdvn")


def multiple(value, step):
    """Structural divisibility witnesses used to establish the loop invariant."""
    if step == 1:
        return True
    if value.num is not None:
        return value.num % step == 0
    if value.op == "and" and step & (step - 1) == 0:
        return any(v.num is not None and v.num % step == 0 for v in value.args)
    if value.op == "sub":
        n, rem = value.args
        return rem.op == "urem" and rem.args[0] is n and rem.args[1].num == step
    return False


def limit(v):
    """Upper bound for constant and masked remainder lengths."""
    if v.num is not None:
        return v.num
    if v.op == "and":
        return min((x.num for x in v.args if x.num is not None), default=2**64-1)
    if v.op == "urem" and v.args[1].num:
        return v.args[1].num - 1
    return 2**64-1


def checked_spec(key, a, b):
    """Independent sign-bit/carry spec, not the widened intrinsic model."""
    add = ":add_" in key
    value = a + b if add else a - b
    if "_u" in key:
        overflow = z.ULT(value, a) if add else z.ULT(a, b)
    else:
        overflow = z.And((a < 0) == (b < 0) if add else (a < 0) != (b < 0),
                         (a < 0) != (value < 0))
    return value, overflow


class Validator:
    def __init__(self, fn, head, cert, timeout_ms=500):
        self.r = r = Region(fn, head)
        self.fn = fn
        if cert in ("fold:general_u32", "fold:general_scalar") and r.loads:
            w = width(r.loads[0].ty)
            cert = MAX if any(v.op == "call" and v.intrinsic == "llvm.umax.i32"
                              for v in r.code) else f"reduce:sum_u{w}_wrapping"
        require(cert in KEYS, "unsupported_cert")
        self.cert = cert
        self.proof = Proof(timeout_ms)
        self.scan = cert.startswith(SCAN) or cert in (SUM, SEEDED)
        self.checked = cert in CHECKED
        self.search = cert == ASCII or cert.startswith(DELIM)
        self.reduce = cert in REDUCE or cert == HAM
        self.stride = int(cert[-1]) if cert.startswith(SCAN) else 1
        self.bits = CHECKED.get(cert, REDUCE.get(cert, 32 if cert in (SUM, SEEDED) else 8))
        self.size = self.bits // 8
        self.site = dict(function=fn.symbol, cert=cert, header=head, preheader=r.pre,
                         exit=r.normal, threshold=64, chunks=1,
                         exit_mode="split_ult_len" if r.split else "single")
        self.env = {}
        self.k = z.BitVec("k", 64)
        self.path = z.BoolVal(True)
        self.reads, self.writes, self.tables = [], [], []
        self.conditions = []
        self.states = {}
        self.narrow = any(v.ty == "<16 x i8>" for v in r.loads)
        self.hit_paths = []
        self.hit_offset = None
        self.no_underflow = []
        self.extent_terms = set()
        self.inputs = []
        self.carry = []
        self.start = 0

    def get(self, v):
        if v in self.env:
            return self.env[v]
        require(v.bb not in self.r.blocks, "unsupported_dataflow")
        if v.num is not None:
            return bv(v.num, width(v.ty))
        if v.ty in VECTORS:
            count, bits = VECTORS[v.ty]
            return tuple(bv(x, bits) for x in v.vector_constant(count))
        if v.ty == "ptr":
            require(v.local or self.cert == REV, "pointer_base")
            result = Pointer(v, bv(0))
        else:
            require(v.local, "undef_or_poison")
            result = z.BitVec(f"in{len(self.env)}", width(v.ty))
        self.env[v] = result
        return result

    def check(self, condition, reason):
        self.proof.check(z.Implies(self.path, condition), reason)

    def tiny_guard(self, n):
        """Look through single-entry blocks for a dominating unsigned cap."""
        b, dst = self.r.pre, self.r.head
        for _ in range(12):
            term = self.fn.blocks[b][-1]
            if term.op == "br" and len(self.fn.succ[b]) == 2:
                cond = term.args[0]
                if cond.op == "icmp" and cond.args[0] is n and cond.args[1].num is not None:
                    bound = cond.args[1].num
                    positive = self.fn.succ[b][0] == dst
                    if ((positive and cond.pred == "ult" or not positive and cond.pred == "uge")
                            and bound <= 16):
                        return True
                    if ((positive and cond.pred in ("ule", "eq") or
                         not positive and cond.pred in ("ugt", "ne")) and bound < 16):
                        return True
            if len(self.fn.pred[b]) != 1:
                break
            b, dst = self.fn.pred[b][0], b
        return False

    def shape(self):
        r = self.r
        if self.search or self.reduce:
            require(not r.stores, "read_only_store")
            u = len(r.loads) // (2 if self.cert == HAM else 1)
        else:
            u = len(r.stores)
        require(1 <= u <= 32, "access_count")
        self.paths = self.search and u == 1
        require(not r.dag or self.paths, "loop_cfg")
        if self.paths:
            require(r.early and len(r.order) <= 8 and len(r.loads) == 1, "early_exit_count")
        else:
            require(len(r.early) == (u if self.search or self.checked else 0), "early_exit_count")
        if self.narrow:
            require(self.cert in (ASCII, HAM) and u == 1 and
                    all(v.ty == "<16 x i8>" for v in r.loads), "vector_shape")
            u = 16
        else:
            require(all(v.ty == f"i{self.bits}" for v in r.loads)
                    and all(v.args[0].ty == f"i{self.bits}" for v in r.stores), "element_width")
        self.u = u
        test = self.fn.blocks[r.latch][-1].args[0]
        require(test.op == "icmp" and not test.pred.startswith("s"), "latch_comparison")
        external = [v for v in test.args if v.bb not in r.blocks]
        require(len(external) == 1, "loop_bound")
        n = external[0]
        self.end = None
        self.suffix = None
        if n.ty == "ptr":
            require(n.op == "gep" and len(n.args) == 2, "end_pointer")
            self.end, n = n, n.args[-1]
            cursors = [init for v, init in r.initial.items() if v.ty == "ptr"]
            if (self.search and len(cursors) == 1 and cursors[0] is not self.end.args[0]
                    and cursors[0].op == "gep"):
                require(test.pred in ("eq", "ne") and self.end.scale == 1, "pointer_comparison")
                self.suffix = cursors[0]
                n = self.suffix_length(n)
            elif self.end.scale != self.size:
                require(self.end.scale == 1 and n.op in ("shl", "mul") and
                        n.args[1].num == (self.size.bit_length() - 1 if n.op == "shl"
                                          else self.size), "end_pointer")
                n = n.args[0]
        if self.scan and n.num in (0, self.stride):
            counts = [x for x, init in r.initial.items()
                      if x.ty == "i64" and init.num is None]
            require(len(counts) == 1, "remaining_count")
            n = r.initial[counts[0]]
        require(n.ty == "i64" and n.bb not in r.blocks, "length_type")
        require(limit(n) >= 16 and not self.tiny_guard(n), "tiny_trip_count")
        require(self.suffix or n.op != "add", "adjusted_length")
        self.length = n
        if self.suffix:
            self.n = self.env[n] = z.BitVec("suffix_length", 64)
            self.env[self.end] = Pointer(self.suffix, self.n, False)
            return
        self.entry_n = self.n = self.extent(n)
        if n.op == "sub" and n.args[1].op != "urem":
            # Generalize after the entry proof. The transition must hold
            # for any length, independent of how the difference was formed.
            self.n = self.env[n] = z.BitVec("length", 64)
        if self.end:
            self.env[self.end] = Pointer(self.end.args[0], self.n * self.size, self.end.ordered)
        if self.cert == REV:
            # rustc hoists src + len for backwards indexing.
            for v in r.code:
                if v.op == "gep":
                    x = v.args[0]
                    if (x.bb not in r.blocks and x.op == "gep" and x.scale == 1
                            and x.args[-1] is n):
                        self.env[x] = Pointer(x.args[0], self.n, x.ordered)

    def suffix_length(self, end):
        """Bind an existing SSA length for a cursor starting inside a slice.

        LLVM can keep the unsliced end while folding a chain of positive
        byte GEPs into the starting cursor. Do not synthesize plan operands.
        """
        r, fn = self.r, self.fn
        p, offsets = self.suffix, []
        while p is not self.end.args[0]:
            require(p.ordered and p.scale == 1 and len(p.args) == 2 and
                    p.args[1].ty == "i64" and len(offsets) < 8, "pointer_comparison")
            offsets.append(p.args[1])
            p = p.args[0]

        terms = {}

        def integer(x):
            if x not in terms:
                require(x.bb not in r.blocks and x.ty == "i64", "end_pointer")
                if x.op in ("add", "sub"):
                    terms[x] = lift(x, integer, self.check)
                elif x.op == "xor" and x.args[1].num == 2**64-1:
                    terms[x] = -integer(x.args[0]) - 1
                else:
                    terms[x] = self.get(x)
            return terms[x]

        total = integer(end)
        start = bv(0)
        safe = []
        for delta in reversed(offsets):
            nxt = start + integer(delta)
            safe.append(z.UGE(nxt, start))
            start = nxt
        safe.append(z.ULE(start, total))
        delta = total - start
        length = chunks.one([x for x in fn.blocks[r.pre] if x.ty == "i64"
                             and x.op in ("add", "sub") and
                             z.is_true(z.simplify(integer(x) == delta))], "end_pointer")
        self.check(integer(length) == delta, "end_pointer")

        def predicate(v):
            require(v.op == "icmp" and v.args[0].ty == "i64"
                    and not v.pred.startswith("s"), "length_guard")
            return compare(v.pred, *(integer(x) for x in v.args))

        # Establish the guard independently. For the subtraction proof
        # collect only facts on mandatory edges before the redirected edge.
        term = fn.blocks[r.pre][-1]
        require(len(set(fn.succ[r.pre])) == 2, "length_guard")
        test = term.args[0]
        require(test.op == "icmp" and test.pred in ("eq", "ne"), "length_guard")
        a, b = (z.simplify(integer(x), bv_sort_ac=True) for x in test.args)
        if a.eq(z.simplify(start, bv_sort_ac=True)):
            a, b = b, a
        goes = compare(test.pred, a, b) == (fn.succ[r.pre][0] == r.head)
        # In BV64, total - start is zero exactly when the two operands
        # agree. Keep the comparison in the original arithmetic form.
        self.check(goes == (z.simplify(total, bv_sort_ac=True) !=
                            z.simplify(start, bv_sort_ac=True)), "length_guard")
        facts = [goes]
        b = r.pre
        for _ in range(16):
            before = fn.reachable(skip=b)
            parents = [x for x in fn.pred[b] if x in before]
            if len(parents) != 1 or parents[0] in r.blocks:
                break
            b, to = parents[0], b
            code = fn.blocks[b]
            inst = code[-1]
            if inst.op == "br" and len(set(fn.succ[b])) == 2:
                test = inst.args[0]
                if (test.op == "icmp" and test.args[0].ty == "i64"
                        and not test.pred.startswith("s")):
                    facts.append(predicate(test) == (fn.succ[b][0] == to))
            # An assume here is executed by *both* versions. In-region
            # assumes are instead proved at their exact execution point.
            for inst in code[:-1]:
                if inst.op == "call" and inst.args and inst.args[0].op == "icmp":
                    test = inst.args[0]
                    if (test.args[0].ty == "i64" and not test.pred.startswith("s")
                            and inst.intrinsic == "llvm.assume"):
                        facts.append(predicate(test))
        self.check(z.Implies(z.And(*facts), z.And(*safe)), "adjusted_length")
        return length

    def extent(self, v):
        """Expand only checked slice arithmetic. Record every subtraction,
        including those below a mask, for the independent entry proof."""
        self.extent_terms.add(v)
        if v in self.env:
            return self.env[v]
        if v.op in ("and", "sub"):
            x, y = v.args
            a = self.extent(x)
            if y.op == "urem":
                require(y.args[0] is x and y.args[1].num == self.u, "adjusted_length")
                if self.u & (self.u - 1):
                    # Avoid a 64-bit divider in the transition proof. For
                    # x = q*u + r, r < u, substituting the remainder gives
                    # the exact bound q*u, with no subtraction wrap.
                    require(v is self.length and v.op == "sub", "adjusted_length")
                    q, rem = z.BitVecs("quotient remainder", 64)
                    valid = z.And(z.ULE(q, (2**64 - 1)//self.u), z.ULT(rem, self.u),
                                  z.UGE(q*self.u + rem, q*self.u))
                    self.check(z.Implies(valid, z.And(
                        z.UGE(q*self.u + rem, rem), q*self.u + rem - rem == q*self.u,
                        (q*self.u != 0) == z.UGE(q*self.u, self.u))), "rounded_length")
                    return self.get(v)
                b = self.env[y] = z.URem(a, bv(self.u))
            else:
                b = self.extent(y)
            if v.op == "sub":
                self.no_underflow.append(z.UGE(a, b))
                self.env[v] = a - b
            else:
                self.env[v] = a & b
        elif v.op == "ptrtoint":
            self.env[v] = lift(v, self.get, self.check)
        return self.get(v)

    def induction(self):
        r = self.r
        k, n, u = self.k, self.n, self.u
        # The update of every PHI is proved, including redundant indices.
        # A free accumulator is universally quantified, never fixed to seed.
        for v, init in r.initial.items():
            update = r.update[v]
            if v.ty == "ptr":
                p = self.get(init)
                link = update
                while link.ordered:
                    link = link.args[0]
                ordered = p.ordered and link is v and update is not v
                self.env[v] = Pointer(p.root, p.offset + k * self.size, ordered)
                self.states[v] = Pointer(p.root, p.offset + (k + u) * self.size)
            elif v.ty == "i64" and init is self.length and self.scan:
                self.env[v], self.states[v] = n - k, n - (k + u)
            elif (v.ty == "i64" and init.num is not None and update.op in ("add", "sub")
                  and any(x.num is not None for x in update.args)):
                require(init.num == 0 or (self.scan and init.num == self.stride),
                        "nonzero_induction")
                require(not self.states or self.start == init.num, "mixed_induction")
                self.start = init.num
                self.env[v], self.states[v] = k, k + u
            else:
                self.carry.append(v)
                self.env[v] = z.BitVec(f"carry{len(self.carry)}", width(v.ty))
        require(self.states, "missing_induction")
        if self.scan and self.carry:
            require(len(self.carry) == self.stride and
                    all(v.ty == f"i{self.bits}" for v in self.carry), "carry_seed")
            if self.cert == SEEDED:
                self.seed = r.initial[self.carry[0]]
                require(not self.start and (self.seed.num is not None or
                        self.seed.op in ("param", "phi", "load")), "carry_seed")
                self.get(self.seed)
            elif self.start:
                require(self.start == 1, "carry_seed")
            else:
                require(all(r.initial[v].num == 0 for v in self.carry), "carry_seed")
            require(u % self.stride == 0, "partial_chunk")
            if self.stride > 1:
                self.site["chunks"] = self.stride
        elif self.scan:
            require(self.start == self.stride and self.cert != SEEDED, "scan_start")
        elif self.reduce:
            bits = 64 if self.cert == HAM else self.bits
            require(len(self.carry) == 1 and self.carry[0].ty == f"i{bits}", "accumulator")
            self.seed = r.initial[self.carry[0]]
            self.get(self.seed)
        else:
            require(not self.carry, "unexpected_phi")
        factor = u // self.site["chunks"]
        require(factor in (1, 2, 4, 8) or self.narrow, "unroll_factor")
        if self.start and u > 1:
            require(self.cert == SUM and self.length.num is not None, "partial_unroll")
        else:
            require(multiple(self.length, u), "partial_unroll")
        if self.start:
            require(all(v.ty == "i64" and r.initial[v].num == self.start
                        for v in self.states), "mixed_induction")
        self.guard()
        if u > 1:
            # Establish the residue class relative to the peeled prefix,
            # including constant and masked lengths.
            if u & (u - 1) == 0:
                self.check((n - self.start) & (u - 1) == 0, "partial_unroll")
            elif self.length.op == "sub":
                # The structural witness is n = x - x % u.
                require(multiple(self.length, u), "partial_unroll")
            else:
                self.check(z.URem(n - self.start, bv(u)) == 0, "partial_unroll")
        # Invariant: k starts at start, advances by U, n-k is a nonzero
        # multiple of U. Hence either the next step is final or another
        # complete group remains. No symbolic 64-bit division is needed.
        nxt = k + u
        self.domain = z.And(z.UGE(k, self.start), z.UGE(n, u), z.ULE(k, n - u),
                            z.Or(nxt == n, z.ULE(nxt, n - u)))
        if u & (u - 1) == 0 and u > 1:
            self.domain = z.And(self.domain, (k - self.start) & (u - 1) == 0,
                                (n - self.start) & (u - 1) == 0)
        self.path = self.domain
        self.check(z.And(z.UGT(nxt, k), z.ULE(nxt, n)), "induction_wrap")

    def guard(self):
        if self.suffix:
            self.empty = self.r.pre if self.r.normal in self.fn.succ[self.r.pre] else None
            return
        r, fn, n = self.r, self.fn, self.entry_n

        def entry(v):
            if v is self.length:
                return n
            if v is self.end:
                return Pointer(v.args[0], n*self.size, v.ordered)
            return self.get(v)

        self.empty = None
        if self.length.num is not None:
            require(self.length.num <= (2**63-1)//self.size, "constant_length")
            return
        b, to = r.pre, r.head
        for _ in range(12):
            term = fn.blocks[b][-1]
            require(term.op == "br", "missing_zero_guard")
            if len(fn.succ[b]) == 2:
                cond = term.args[0]
                require(cond.op == "icmp" and not cond.pred.startswith("s"), "length_guard")
                require(any(v in self.extent_terms or v is self.end for v in cond.args),
                        "unrelated_guard")
                self.env[cond] = lift(cond, entry, self.check)
                goes = r.branch(b, to, self.get)
                other = fn.succ[b][int(fn.succ[b][0] == to)]
                # Only the edge into the header is split. A separate empty
                # handler and all of its PHIs remain on the original path.
                if other == r.normal:
                    self.empty = b
                if (self.length.op == "and" and self.u > 1 and
                        self.length.args[0] in cond.args and cond.pred in ("eq", "ne")
                        and any(x.num == 1 for x in cond.args) and len(fn.pred[b]) == 1):
                    # The zero and single-element dispatches can be separate.
                    prev, = fn.pred[b]
                    branch = fn.blocks[prev][-1]
                    if branch.op == "br" and len(fn.succ[prev]) == 2:
                        test = branch.args[0]
                        require(test.op == "icmp", "unroll_guard")
                        self.env[test] = lift(test, entry, self.check)
                        goes = z.And(r.branch(prev, b, self.get), goes)
                safe = z.And(*self.no_underflow)
                if self.u & (self.u - 1) and self.length.op == "sub":
                    safe = z.And(safe, z.Or(n == 0, z.UGE(n, self.u)))
                self.check(z.Implies(safe, goes == z.UGT(n, self.start)), "length_guard")
                if self.no_underflow:
                    # A nonzero modular difference alone is insufficient.
                    # Use only branch facts on a single-predecessor chain.
                    facts = [goes]
                    for _ in range(12):
                        if len(fn.pred[b]) != 1:
                            break
                        b, to = fn.pred[b][0], b
                        inst = fn.blocks[b][-1]
                        if inst.op == "br" and len(fn.succ[b]) == 2:
                            test = inst.args[0]
                            if (test.op == "icmp" and test.args[0].ty == "i64" and
                                    all(x in self.extent_terms or x.num is not None
                                        for x in test.args)):
                                self.env[test] = lift(test, entry, self.check)
                                facts.append(r.branch(b, to, self.get))
                    self.check(z.Implies(z.And(*facts), safe), "adjusted_length")
                return
            require(len(fn.pred[b]) == 1, "missing_zero_guard")
            b, to = fn.pred[b][0], b
        raise Reject("missing_zero_guard")

    def instruction(self, v):
        if v.op in ("phi", "br", "switch"):
            return
        if v.op in ("load", "store"):
            addr = self.get(v.args[-1])
            require(isinstance(addr, Pointer), "pointer")
            if v.op == "load":
                if addr.root.local is None:
                    require(self.cert == REV, "global_load")
                    table = addr.root.table()
                    # Finite exhaustive QF_BV obligation; the table value is
                    # abstract only after all entries and the index are checked.
                    self.check(bv(int.from_bytes(table), 2048) ==
                               bv(int.from_bytes(IUPAC), 2048), "lut_mismatch")
                    data = z.BitVec(f"lut{len(self.tables)}", 8)
                    self.tables.append((addr, data))
                else:
                    if v.ty in VECTORS:
                        count, bits = VECTORS[v.ty]
                        data = tuple(z.BitVec(f"read{len(self.reads)}_{j}", bits)
                                     for j in range(count))
                        for j, x in enumerate(data):
                            self.reads.append((Pointer(addr.root, addr.offset + j), x,
                                               len(self.writes)))
                    else:
                        data = z.BitVec(f"read{len(self.reads)}", self.bits)
                        self.reads.append((addr, data, len(self.writes)))
                self.env[v] = data
            else:
                data = self.get(v.args[0])
                if v.args[0].ty in VECTORS:
                    for j, x in enumerate(data):
                        self.writes.append((Pointer(addr.root, addr.offset + j), x,
                                            len(self.conditions)))
                else:
                    self.writes.append((addr, data, len(self.conditions)))
            return
        self.env[v] = lift(v, self.get, self.check)

    def execute(self):
        r = self.r
        incoming = defaultdict(dict)
        for b in r.order:
            if b != r.head:
                self.path = z.Or(*incoming[b].values())
            for inst in self.fn.blocks[b]:
                if inst.op == "phi" and b != r.head:
                    width(inst.ty)
                    value = bv(0, width(inst.ty))
                    for src, x in inst.incoming.items():
                        value = z.If(incoming[b][src], self.get(x), value)
                    self.env[inst] = value
                else:
                    if inst.op == "load" and self.paths:
                        self.proof.check(z.Implies(self.domain, self.path), "conditional_load")
                    self.instruction(inst)
            if b == r.latch:
                break
            path = self.path
            for dst, take in r.edges(b, self.get).items():
                edge = z.And(path, take)
                if dst in r.order:
                    incoming[dst][b] = edge
                else:
                    self.conditions.append(take)
                    self.hit_paths.append(edge)
                    if b in r.bridge:
                        self.path = edge
                        for inst in self.fn.blocks[dst]:
                            self.instruction(inst)
            self.path = path
        self.check(r.branch(r.latch, r.head, self.get) == z.ULT(self.k + self.u, self.n),
                   "latch_mismatch")
        for phi, want in self.states.items():
            actual = self.get(r.update[phi])
            if isinstance(want, Pointer):
                require(actual.root is want.root, "pointer_recurrence")
                actual, want = actual.offset, want.offset
            self.check(actual == want, "induction_step")
        self.path = self.domain

    def address(self, addr, base, idx):
        require(addr.root is base and base.ty == "ptr" and base.local, "wrong_base")
        self.check(z.And(z.ULT(idx, self.n), addr.offset == idx * self.size), "address_or_bounds")
        if self.size > 1:
            # The full last element, including its final byte, must fit
            # under the leaf's signed byte-length precondition.
            extent = self.n * self.size
            self.check(z.Implies(z.ULE(self.n, (2**63-1)//self.size),
                                 z.ULT(addr.offset + self.size-1, extent)), "byte_bounds")

    def delimiters(self):
        count = int(self.cert[-1])
        keys = []
        for v in self.r.code:
            if v.op == "icmp" and v.args[0].ty == "i8" and v.pred in ("eq", "ne"):
                for x in v.args:
                    if x.bb not in self.r.blocks and x not in keys:
                        keys.append(x)
            if v.op == "switch":
                for x in v.cases:
                    if x not in keys:
                        keys.append(x)
        require(len(keys) == count, "delimiter_count")
        return keys

    def streams(self, count):
        require(len(self.reads) == count * self.u, "read_count")
        # Order independent checked inputs by formal argument order, not
        # the instruction order chosen by an untrusted producer.
        bases = list(dict.fromkeys(p.root for p, _, _ in self.reads))
        require(len(bases) == count, "stream_count")
        if count > 1 and all(p in self.fn.params for p in bases):
            bases.sort(key=self.fn.params.index)
        self.inputs = bases
        data = defaultdict(list)
        for p, val, _ in self.reads:
            j = len(data[p.root])
            idx = self.k + j
            self.address(p, p.root, self.n - 1 - idx if self.cert == REV else idx)
            data[p.root].append(val)
        require(all(len(rows) == self.u for rows in data.values()), "stream_length")
        return [data[p] for p in bases]

    def search_step(self):
        (xs,) = self.streams(1)
        delim = [] if self.cert == ASCII else self.delimiters()
        hits = [z.UGE(x, 128) if self.cert == ASCII else
                z.Or(*[x == self.get(d) for d in delim]) for x in xs]
        if self.paths:
            self.check(z.Or(*self.hit_paths) == z.Or(*hits), "search_predicate")
            # Independent scalar first-hit specification, including the
            # offset inside a narrow vector and priority of the low lane.
            self.hit_offset = bv(self.u)
            for j in reversed(range(self.u)):
                self.hit_offset = z.If(hits[j], bv(j), self.hit_offset)
        else:
            for j, hit in enumerate(hits):
                self.check(self.conditions[j] == hit, "search_predicate")
        self.args = [*self.inputs, self.length, *delim]

    def reduce_step(self):
        ham = self.cert == HAM
        rows = self.streams(2 if ham else 1)
        acc = self.carry[0]
        total = self.env[acc]
        for j, x in enumerate(rows[0]):
            if ham:
                total += z.ZeroExt(63, flag(x != rows[1][j]))
            elif self.cert == MAX:
                total = z.If(z.UGT(x, total), x, total)
            else:
                total += x
        self.check(self.get(self.r.update[acc]) == total, "reduction_step")
        self.total = total
        self.args = [*self.inputs, self.length]
        if self.cert == MAX:
            self.args.append(self.seed)
        elif self.seed.num != 0:
            self.site["post_add"] = self.seed.token()

    def checked_step(self):
        left, right = self.streams(2)
        for j, (a, b) in enumerate(zip(left, right)):
            _, val, checks = self.writes[j]
            require(checks == j + 1, "store_before_check")
            want, overflow = checked_spec(self.cert, a, b)
            self.check(self.conditions[j] == overflow, "overflow_predicate")
            self.check(z.Implies(z.Not(overflow), val == want), "checked_value")
        self.args = [*self.inputs, self.dst, self.length]

    def reverse_step(self):
        (xs,) = self.streams(1)
        require(len(self.tables) == self.u and self.dst is not self.inputs[0], "lut_footprint")
        for j, (p, lut) in enumerate(self.tables):
            self.check(p.offset == z.ZeroExt(56, xs[j]), "lut_index")
            self.check(self.writes[j][1] == lut, "lut_result")
        self.args = [*self.inputs, self.dst, self.length]

    def peeled_seed(self):
        """Prove the forwarded value is still dst[0] at the redirected edge."""
        seed = self.r.initial[self.carry[0]]
        pre = self.fn.blocks[self.r.pre][:-1]
        if seed.op == "load":
            require(seed in pre and seed.args[0] is self.dst, "initial_address")
            origin = seed
        else:
            # A forwarded store can survive initialization of the disjoint
            # suffix. Check byte intervals at a common inbounds root.
            require(self.cert == SUM, "carry_seed")
            origin = next((v for v in reversed(pre) if v.op == "store"), None)
            require(origin and origin.args == [seed, self.dst], "carry_seed")
        origin.memory_check()
        for v in pre[pre.index(origin)+1:]:
            if v.op in ("gep", "add", "sub", "icmp", "and"):
                continue
            require(v.op == "call" and v.intrinsic == "llvm.memcpy.p0.p0.i64"
                    and v.args[3].num == 0, "seed_clobber")
            out, _, count = v.args[:3]
            require(out.ordered and self.dst.ordered and out.args[0] is self.dst.args[0]
                    and out.args[-1].ty == self.dst.args[-1].ty == "i64", "seed_clobber")
            a = self.get(self.dst.args[-1]) * self.dst.scale
            b = self.get(out.args[-1]) * out.scale
            self.check(z.And(z.UGE(a + self.size, a), z.ULE(a + self.size, b),
                             z.UGE(b + self.get(count), b)), "seed_clobber")
        # The zero-seeded full scan's first output and carry are exactly
        # the original element. The remaining induction starts at one.
        first = self.get(seed)
        self.check(first + bv(0, self.bits) == first, "carry_seed")

    def scan_step(self):
        d = self.stride
        if self.carry:
            (xs,) = self.streams(1)
            require(self.inputs == [self.dst] or self.cert == SUM, "scan_buffer")
            if self.start:
                require(self.inputs == [self.dst], "initial_address")
                self.peeled_seed()
            # Determine carry lane by its backedge value, independent of
            # LLVM's permutation of simultaneous PHIs.
            lanes = []
            for j in range(d):
                last = self.r.stores[self.u - d + j].args[0]
                phis = [v for v in self.carry if self.r.update[v] is last]
                require(len(phis) == 1, "carry_recurrence")
                lanes.append(phis[0])
            require(len(set(lanes)) == d, "duplicate_carry")
            for j, x in enumerate(xs):
                if self.inputs[0] is self.dst:
                    require(self.reads[j][2] <= j, "read_after_write")
                prev = self.env[lanes[j]] if j < d else self.writes[j-d][1]
                self.check(self.writes[j][1] == prev + x, "scan_value")
        else:
            require(len(self.reads) == 2*self.u, "scan_footprint")
            for j, (_, value, _) in enumerate(self.writes):
                (a, x, s), (b, y, t) = self.reads[2*j:2*j+2]
                require(a.root is b.root is self.dst and s == t == j, "scan_buffer")
                here = (self.k + j) * self.size
                prev = (self.k + j - d) * self.size
                self.check(z.And(z.ULT(self.k + j - d, self.n),
                                 z.Or(z.And(a.offset == here, b.offset == prev),
                                      z.And(b.offset == here, a.offset == prev))), "scan_stride")
                self.check(value == x + y, "scan_value")
        self.args = [self.dst, self.length]
        if self.cert == SEEDED:
            self.args.append(self.seed)
            self.total = self.writes[-1][1]
        if self.inputs and self.inputs[0] is not self.dst:
            self.args.insert(1, self.inputs[0])

    def specification(self):
        if self.writes:
            self.dst = self.writes[0][0].root
            for j, (addr, _, _) in enumerate(self.writes):
                self.address(addr, self.dst, self.k + j)
        if self.search:
            self.search_step()
        elif self.reduce:
            self.reduce_step()
        elif self.checked:
            self.checked_step()
        elif self.scan:
            self.scan_step()
        else:
            self.reverse_step()
        self.site["args"] = [v.token() for v in self.args]
        if self.writes:
            pairs = []
            for src in self.inputs:
                if src is self.dst:
                    require(self.scan, "aliased_output")
                elif not (src.op == self.dst.op == "param" and (src.noalias or self.dst.noalias)):
                    pairs.append(dict(a_ptr=self.dst.token(), b_ptr=src.token(),
                                      len=self.length.token(), elem_bytes=self.size))
            if pairs:
                self.site["disjoint_pairs"] = pairs

    def result(self, v, lane):
        """Binding for one original incoming edge. Never substitute a loaded value."""
        self.path = self.domain if lane is not None else z.And(self.domain, self.k + self.u == self.n)
        require(v.op != "load" or v.bb not in self.r.blocks, "loaded_value_escape")
        if self.reduce or self.cert == SEEDED:
            require(v.ty == self.carry[0].ty, "reduction_escape")
            self.check(self.get(v) == self.total, "reduction_result")
            return "$result"
        require(self.search or self.checked, "unexpected_escape")
        if self.search and self.paths and lane is not None:
            self.path = self.hit_paths[lane]
            idx = self.k + self.hit_offset
        else:
            idx = self.n if lane is None else self.k + lane
        if v.ty == "i64":
            self.check(self.get(v) == idx, "index_result")
            if self.r.split and lane is None:
                return self.length.token()
            return "$result"
        require(self.search and v.ty == "ptr", "exit_type")
        p = self.get(v)
        require(p.root is self.inputs[0], "pointer_result_base")
        self.check(p.offset == idx, "pointer_result")
        self.site["base_ptr"] = p.root.token()
        return "$end_ptr" if self.r.split and lane is None else "$result_ptr"

    def exits(self):
        r, fn = self.r, self.fn
        if r.split:
            self.site["early_exit"] = r.hit
        bindings = {b: {} for b in r.exits}
        handled = set()
        for dst, edges in r.exits.items():
            for phi in fn.blocks[dst]:
                if phi.op != "phi":
                    break
                vals = [phi.incoming[src] for src, _ in edges]
                # All predecessors from the removed region must agree on a
                # single expressible fast-edge value for each destination PHI.
                external = len(set(vals)) == 1 and vals[0].bb not in r.blocks
                # A separate miss block can also receive unchanged state
                # (e.g. a status code) besides the actual search result.
                passthrough = self.scan or self.cert == REV
                if r.split and dst == r.normal:
                    passthrough |= vals[0].ty not in ("ptr", "i64")
                    passthrough |= (self.search and fn.blocks[dst][-1].op != "ret" and
                                    (vals[0].num is not None or vals[0] in self.inputs))
                if external and passthrough:
                    token = vals[0].token()
                else:
                    tokens = {self.result(x, lane) for x, (_, lane) in zip(vals, edges)}
                    require(len(tokens) == 1, "inconsistent_exit")
                    token = tokens.pop()
                bindings[dst][phi.local] = token
                for j, src in enumerate(phi.sources):
                    if src in r.blocks:
                        handled.add((phi, j))
                if self.empty in phi.incoming and token in ("$result", "$result_ptr"):
                    x = phi.incoming[self.empty]
                    if self.reduce or self.cert == SEEDED:
                        require(x is self.seed, "empty_seed")
                    elif token == "$result_ptr":
                        require(x is self.inputs[0] or x is self.end, "empty_pointer")
                    else:
                        require(x.num == 0 or x is self.length, "empty_result")

        # A non-LCSSA use can be served by a merge at one dedicated exit
        # only. Check dominance of *the use edge* for downstream PHIs.
        avoided = {}
        for b in r.blocks:
            for v in fn.blocks[b]:
                for user, j in fn.users[v]:
                    if user.bb in r.blocks or (user, j) in handled:
                        continue
                    use = user.sources[j] if user.op == "phi" else user.bb
                    possible = []
                    for dst in r.exits:
                        if not all(p in r.blocks for p in fn.pred[dst]):
                            continue
                        if dst not in avoided:
                            avoided[dst] = fn.reachable(skip=dst)
                        if use not in avoided[dst]:
                            possible.append(dst)
                    require(len(possible) == 1 and v.local, "unbound_escape")
                    dst = possible[0]
                    tokens = {self.result(v, lane) for _, lane in r.exits[dst]}
                    require(len(tokens) == 1, "inconsistent_escape")
                    bindings[dst][v.local] = tokens.pop()
        if self.search or self.checked or self.reduce:
            dst = r.hit if r.split else r.normal
            require(any(x in ("$result", "$result_ptr") for x in bindings[dst].values()),
                    "missing_result")
        if r.split:
            term = fn.blocks[r.normal][-1]
            if term.op == "ret" and term.args:
                value = term.args[0]
                if value.bb != r.normal and value.ty in ("i64", "ptr"):
                    self.result(value, None)
            self.site.update(early_incoming=bindings[r.hit], normal_incoming=bindings[r.normal])
        else:
            self.site["incoming"] = bindings[r.normal]

    def run(self):
        if self.scan and self.stride == 4 and any(v.ty == "<4 x i8>" for v in self.r.loads):
            return chunks.vector_scan(self)
        if chunks.candidate(self):
            return chunks.prove(self)
        self.shape()
        self.induction()
        self.execute()
        self.specification()
        self.exits()
        self.site["tv_proof"] = self.proof.prove(self.r.digest(self.cert),
                                                 self.u // self.site["chunks"])
        return self.site

"""One-step induction over arbitrary lanes and loop-carried state.

Byte searches prove the scalar reads through the first hit (or all n bytes
on a miss). Only the pinned aligned leaves may extend those reads to the
intersecting 32-byte blocks. This relies on stable ordinary x86-64 Linux
memory with page-granular read permissions. The flat-memory AnTT proofs
allow arbitrary surrounding byte values. They do not model MMIO, concurrent
mapping changes, sanitizers or speculative execution. Other search leaves
need an independent full-extent witness on the redirected edge.

Other leaf contracts retain their valid, non-wrapping slice requirements.
QF_BV checks relative footprints. Distinct writable/readable ranges require
static noalias or a plan guard.
"""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import z3 as z

from . import bounds, byte_class, chunks, fp, horizontal, transforms
from .byte_class import BYTE_CLASSES
from .bv import Pointer, Proof, VECTORS, bv, flag, lift, width
from .llvm import Reject, require
from .region import Region
from .transforms import REV

ASCII = "bytes:find_first_non_ascii"
DELIM = "bytes:find_first_delim"
HAM = "bytes:hamming_u8"
COUNT = "bytes:count_byte"
SUM = "scan:prefix_sum_u32"
SEEDED = SUM + "_seeded"
SCAN = "scan:prefix_add_u8_s"
COUNT_LUT = "bytes:count_nibble_lut"
COUNTS = (COUNT, COUNT_LUT)
MAX = "reduce:max"
REDUCE = {"reduce:sum_u32_wrapping": 32, "reduce:sum_u64_wrapping": 64, MAX: 32}
CHECKED = {f"checked:{op}_{sign}{w}": w
           for op in ("add", "sub") for sign in "iu" for w in (32, 64)}
KEYS = {*fp.ABIS, *BYTE_CLASSES, ASCII, HAM, *COUNTS, SUM, SEEDED, *transforms.ABIS, *REDUCE, *CHECKED,
        *(prefix + str(d) for d in range(1, 5) for prefix in (SCAN, DELIM))}


# Pin the complete TSV rows (including code, ABI, bridge and both checkers).
# A name or discovery hint alone cannot grant the aligned-load exemption.
CERT_TABLE = Path(__file__).resolve().parents[2] / "certs/pare_certs.tsv"
PAGE_SAFE = {
    "bytes:find_first_byte_class": "7f469081977a920b6321339c6cbd5fe6ff0b1c9db719a8fa90d84873cd2bf172",
    "bytes:find_first_delim1": "349d828f13bcc9e2766ec4c8cc5202234d1f49d9fe2abf62832a0cce477a097e",
    "bytes:find_first_delim2": "8f27fe159559cbff52ad643f4f210421d3b78eb9d0109701815b19148522e824",
    "bytes:find_first_delim3": "d9db456e39adec937a22327c1567331c9e8427f31c2c89301722d617c8734fc3",
    "bytes:find_first_delim4": "81a4e8f797c6a102c62b7c53536a24cbeac5b247d6f65796d57f9576165da9a7",
    "bytes:find_first_nibble_lut": "5485397a20ca8d2d9a5d361e12c28354faf8c09fb9b9d3ae82028905ed4915ce",
    "bytes:find_first_non_ascii": "51682c83db829ab563a48435e542636c2f9043ae69e84877c315dcc95fd079b6",
}


def page_safe(key):
    if key not in PAGE_SAFE:
        return False
    prefix = key.encode() + b"\t"
    rows = [row for row in CERT_TABLE.read_bytes().splitlines() if row.startswith(prefix)]
    return len(rows) == 1 and sha256(rows[0]).hexdigest() == PAGE_SAFE[key]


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
    def __init__(self, fn, head, cert, timeout_ms=500, *, catalog=None):
        self.catalog = catalog
        self.fp = cert in fp.ABIS
        self.r = r = (fp.Region(fn, head) if self.fp else
                      Region(fn, head, multi_entry=cert.startswith("bytes:")))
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
        self.search = cert in BYTE_CLASSES or cert == ASCII or cert.startswith(DELIM)
        self.count = cert in COUNTS
        self.transform = cert in transforms.ABIS
        self.reduce = cert in fp.REDUCTIONS or cert in REDUCE or self.count or cert == HAM
        self.stride = int(cert[-1]) if cert.startswith(SCAN) else 1
        self.bits = CHECKED.get(cert, REDUCE.get(cert, 32 if cert in (SUM, SEEDED) else 8))
        if self.fp:
            self.bits = int(cert[-2:])
            self.fp_ty = "float" if self.bits == 32 else "double"
        self.size = self.bits // 8
        self.site = dict(function=fn.symbol, cert=cert, header=head, preheader=r.pre,
                         exit=r.normal, threshold=64, chunks=1,
                         exit_mode="split_ult_len" if r.split else "single")
        self.env = {}
        self.k = z.BitVec("k", 64)
        self.path = z.BoolVal(True)
        self.paths = False
        self.reads, self.writes = [], []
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
        self.lookup = set()
        self.cursor = None
        self.origin = None
        self.explicit_end = False
        self.countdown = None
        self.fused = None
        self.dominates = {}
        self.literal_args = []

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
            require(v.local or (self.transform or self.search or self.count) and v.table, "pointer_base")
            result = Pointer(v, bv(0))
        else:
            require(v.local, "undef_or_poison")
            result = z.BitVec(f"in{len(self.env)}", width(v.ty))
        self.env[v] = result
        return result

    def check(self, condition, reason):
        self.proof.check(z.Implies(self.path, condition), reason)

    def verify_witness(self, value, entry, expected, reason):
        """Check before rebasing, independent of the transition path or guard."""
        require(value.ty == "i64" and value.local and bounds.available(self, value), reason)
        equality = entry.get(value) == expected
        self.proof.check(z.simplify(equality, bv_sort_ac=True), reason)

    def tiny_guard(self, n):
        """Reject a fast edge that cannot reach the actual dispatch threshold."""
        threshold = self.site["threshold"]
        if limit(n) < threshold:
            return True
        def capped(cond, positive):
            if cond.op != "icmp" or n not in cond.args:
                return False
            left, right = cond.args
            pred = cond.pred
            if right is n:
                right = left
                pred = {"ugt": "ult", "uge": "ule", "ult": "ugt", "ule": "uge"}.get(pred, pred)
            if right.num is None:
                return False
            if not positive:
                pred = {"uge": "ult", "ugt": "ule", "ne": "eq"}.get(pred)
            return ((pred == "ult" and right.num <= threshold) or
                    (pred in ("ule", "eq") and right.num < threshold))

        fn, pre = self.fn, self.r.pre
        if any(capped(cond, take) for cond, take in bounds.guards(fn, self.r)):
            return True
        # A diamond can obscure a dominating guard. Only walk the CFG for
        # actual caps on this SSA length. Removing the capped edge must
        # disconnect the selected preheader from the function entry.
        for cond, _ in fn.users[n]:
            if cond.op != "icmp":
                continue
            for branch, _ in fn.users[cond]:
                b = branch.bb
                if b == pre or branch.op != "br" or len(fn.succ[b]) != 2:
                    continue
                for i in (0, 1):
                    if not capped(cond, i == 0):
                        continue
                    work, seen = [fn.entry], set()
                    while work:
                        block = work.pop()
                        if block == pre:
                            break
                        if block not in seen:
                            seen.add(block)
                            work.extend([fn.succ[b][1-i]] if block == b else fn.succ[block])
                    else:
                        return True
        return False

    def fused_latch(self, test):
        """Propose Hit and Done for a single branch exiting on either.

        Both the full branch and its two logical exits are checked against
        the same raw transition. No branch is removed from the LLVM CFG.
        """
        r = self.r
        require(r.head == r.latch and not self.narrow, "early_exit_count")
        continuing = self.fn.succ[r.head][0] == r.head
        if test.op == ("and" if continuing else "or"):
            a, b = test.args
        elif test.op == "select":
            a, yes, no = test.args
            if continuing:
                require(no.num == 0, "latch_comparison")
                b = yes
            else:
                require(yes.num == 1, "latch_comparison")
                b = no
        else:
            raise Reject("early_exit_count")
        if a.op == "icmp" and a.args[0].ty in ("i64", "ptr"):
            a, b = b, a
        self.fused = a, continuing
        # The same physical edge can carry a hit or a final miss. Check
        # both interpretations of every escaping SSA value.
        r.exits[r.normal].append((r.latch, 0))
        return b

    def shape(self):
        r = self.r
        if self.search or self.reduce:
            require(not r.stores, "read_only_store")
            if self.search or self.count:
                for load in r.loads:
                    addr = load.args[0]
                    while addr.op == "gep":
                        addr = addr.args[0]
                    if addr.op == "constant":
                        require(addr.table, "global_load")
                        self.lookup.add(load)
            u = (len(r.loads) - len(self.lookup)) // (2 if self.cert == HAM else 1)
        else:
            u = len(r.stores)
        if self.fp:
            u = fp.shape(self)
        require(1 <= u <= 32, "access_count")
        self.paths = self.search and u == 1
        require(not r.dag or self.paths or self.count and u == 1, "loop_cfg")
        test = self.fn.blocks[r.latch][-1].args[0]
        if self.paths:
            require(len(r.order) <= 8, "early_exit_count")
            if not r.early:
                test = self.fused_latch(test)
        else:
            require(len(r.early) == (u if self.search or self.checked else 0), "early_exit_count")
        if self.narrow:
            require(self.cert in (ASCII, HAM) and u == 1 and
                    all(v.ty == "<16 x i8>" for v in r.loads), "vector_shape")
            u = 16
        elif not self.fp:
            require(all(v.ty == f"i{self.bits}" for v in r.loads)
                    and all(v.args[0].ty == f"i{self.bits}" for v in r.stores), "element_width")
        self.u = u
        self.bound_test = test
        require(test.op == "icmp" and not test.pred.startswith("s"), "latch_comparison")
        external = [v for v in test.args if v.bb not in r.blocks]
        require(len(external) == 1, "loop_bound")
        n = external[0]
        self.end = None
        self.suffix = None
        cursors = [x for v, x in r.initial.items() if v.ty == "ptr"]
        positions = [v for v, init in r.initial.items() if v.ty == "i64" and init.num != 0]
        byte_loop = self.search or self.count or self.cert == HAM
        if byte_loop and n.num == 0:
            # A latch can test (bound - next) != 0. Keep the subtraction
            # in the raw step so an off-by-one or a wrong operand fails.
            rem = next(x for x in test.args if x is not n)
            if rem.op == "sub" and rem.args[0].bb not in r.blocks and rem.args[0].local:
                n = rem.args[0]
        if byte_loop:
            self.countdown = bounds.remaining(self, n)
        if self.countdown:
            n = r.initial[self.countdown]
        elif (byte_loop and n.ty == "ptr" and len(cursors) == 1 and
                (n.op != "gep" or cursors[0] is not n.args[0])):
            n = bounds.pointer_range(self, cursors[0], n)
        elif n.ty == "ptr":
            require(n.op == "gep" and len(n.args) == 2, "end_pointer")
            self.end, n = n, n.args[-1]
            if self.end.scale != self.size:
                require(self.end.scale == 1 and n.op in ("shl", "mul") and
                        n.args[1].num == (self.size.bit_length() - 1 if n.op == "shl"
                                          else self.size), "end_pointer")
                n = n.args[0]
        elif self.search and positions:
            # A redundant countdown seeded by n is not an absolute cursor.
            # The latch selects the candidate, and induction checks all PHIs.
            cursors = [v for v in positions if r.initial[v] is not n]
            if len(cursors) > 1:
                cursors = [v for v in cursors if r.update[v] in test.args]
                require(len(cursors) == 1, "cursor_induction")
            if cursors:
                require(self.u == 1, "cursor_induction")
                n = bounds.index_range(self, cursors[0], n)
        if self.scan and n.num in (0, self.stride):
            counts = [x for x, init in r.initial.items()
                      if x.ty == "i64" and init.num is None]
            require(len(counts) == 1, "remaining_count")
            n = r.initial[counts[0]]
        require(n.ty == "i64" and n.bb not in r.blocks, "length_type")
        require(not self.tiny_guard(n), "tiny_trip_count")
        require(self.suffix or n.op != "add" or byte_loop and self.u == 1, "adjusted_length")
        self.length = n
        if self.suffix:
            return
        self.entry_n = self.n = self.extent(n)
        if n.op == "sub" and n.args[1].op != "urem":
            # Generalize after the entry proof. The transition must hold
            # for any length, independent of how the difference was formed.
            self.n = self.env[n] = z.BitVec("length", 64)
        if self.end:
            self.env[self.end] = Pointer(self.end.args[0], self.n * self.size, self.end.ordered)
        if self.cert in transforms.REVERSE:
            # rustc hoists src + len for backwards indexing.
            for v in r.code:
                if v.op == "gep":
                    x = v.args[0]
                    if (x.bb not in r.blocks and x.op == "gep" and x.scale == 1
                            and x.args[-1] is n):
                        self.env[x] = Pointer(x.args[0], self.n, x.ordered)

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
            elif v is self.cursor or self.cursor and v.ty == "i64" and init is self.origin:
                self.env[v] = self.get(init) + k
                self.states[v] = self.env[v] + u
            elif (v is self.countdown or v.ty == "i64" and init is self.length
                  and (self.scan or self.search and self.u == 1 and init.local)):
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
                if not self.fp:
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
        elif self.fp and self.reduce:
            require(len(self.carry) == 1 and self.carry[0].ty == self.fp_ty, "accumulator")
            self.seed = r.initial[self.carry[0]]
        elif self.reduce:
            bits = 64 if self.count or self.cert == HAM else self.bits
            require(len(self.carry) == 1 and self.carry[0].ty == f"i{bits}", "accumulator")
            self.seed = r.initial[self.carry[0]]
            self.get(self.seed)
        else:
            require(not self.carry, "unexpected_phi")
        factor = u // self.site["chunks"]
        require(factor in (1, 2, 4, 8) or self.narrow or self.fp and factor in (16, 32),
                "unroll_factor")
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
        if self.fp and self.length.op == "and":
            fp.mask_guard(self)
            return
        general = (self.search or self.count or self.cert == HAM) and (self.u == 1 or self.lookup)
        if general:
            cond = next(iter(bounds.guards(fn, r)), (None, None))[0]
            if (self.countdown or self.length.op == "add" or cond is None or
                    not any(v in self.extent_terms or v is self.end for v in cond.args)):
                self.empty = r.pre if r.normal in fn.succ[r.pre] else None
                bounds.nonempty(self)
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
                if self.lookup and not self.no_underflow:
                    # Validators often nest the search inside a size cap.
                    # Only the redirected edge must imply nonemptiness.
                    facts = [goes]
                    for test, positive in bounds.guards(fn, r):
                        if (test.op == "icmp" and self.length in test.args
                                and test.args[0].ty == "i64"):
                            facts.append((lift(test, entry, self.check) == 1) == positive)
                    self.check(z.Implies(z.And(*facts), n != 0), "length_guard")
                else:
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
        if self.fp and fp.data(v):
            return  # Checked by SSA identity, including operand order, in fp.prove.
        if v.op in ("phi", "br", "switch"):
            return
        if v.op in ("load", "store"):
            addr = self.get(v.args[-1])
            require(isinstance(addr, Pointer), "pointer")
            if v.op == "load":
                if addr.root.local is None:
                    table = addr.root.table
                    require(v in self.lookup or self.transform and len(table) == 256, "global_load")
                    self.check(z.ULT(addr.offset, len(table)), "table_bounds")
                    self.env[v] = byte_class.select(table, addr.offset)
                    return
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
        # Keep induction facts out of P(byte). Reachability and load safety
        # use the domain, while predicate synthesis sees only the branch DAG.
        route = z.BoolVal(True)
        self.predicates = []
        for b in r.order:
            if b != r.head:
                route = z.Or(*incoming[b].values())
                self.path = z.And(self.domain, route)
            for inst in self.fn.blocks[b]:
                if inst.op == "phi" and b != r.head:
                    width(inst.ty)
                    value = bv(0, width(inst.ty))
                    for src, x in inst.incoming.items():
                        value = z.If(incoming[b][src], self.get(x), value)
                    self.env[inst] = value
                else:
                    if inst.op == "load" and (self.paths or self.count) and inst not in self.lookup:
                        self.proof.check(z.Implies(self.domain, self.path), "conditional_load")
                    self.instruction(inst)
            if b == r.latch:
                break
            path = self.path
            for dst, take in r.edges(b, self.get).items():
                edge = z.And(route, take)
                if dst in r.order:
                    incoming[dst][b] = edge
                else:
                    self.conditions.append(take)
                    self.predicates.append(edge)
                    self.hit_paths.append(z.And(self.domain, edge))
                    if b in r.bridge:
                        self.path = self.hit_paths[-1]
                        for inst in self.fn.blocks[dst]:
                            self.instruction(inst)
            self.path = path
        more = z.ULT(self.k + self.u, self.n)
        miss = self.k + self.u == self.n
        if self.fused:
            predicate, continuing = self.fused
            hit = self.get(predicate) == int(not continuing)
            self.check((self.get(self.bound_test) == int(continuing)) == more, "latch_bound")
            self.predicates.append(hit)
            self.hit_paths.append(z.And(self.domain, hit))
            more = z.And(z.Not(hit), more)
            miss = z.And(z.Not(hit), miss)
        self.miss_path = z.And(self.path, miss)
        self.check(r.branch(r.latch, r.head, self.get) == more, "latch_mismatch")
        for phi, want in self.states.items():
            actual = self.get(r.update[phi])
            if isinstance(want, Pointer):
                require(actual.root is want.root, "pointer_recurrence")
                actual, want = actual.offset, want.offset
            self.check(actual == want, "induction_step")
        self.path = self.domain

    def address(self, addr, base, idx):
        require(addr.root is base and base.ty == "ptr" and base.local, "wrong_base")
        offset = idx * self.size
        if self.cursor:
            offset += self.get(self.origin)
        self.check(z.And(z.ULT(idx, self.n), addr.offset == offset), "address_or_bounds")
        if self.size > 1:
            # The full last element, including its final byte, must fit
            # under the leaf's signed byte-length precondition.
            extent = self.n * self.size
            self.check(z.Implies(z.ULE(self.n, (2**63-1)//self.size),
                                 z.ULT(addr.offset + self.size-1, extent)), "byte_bounds")

    def delimiters(self):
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
            self.address(p, p.root, self.n - 1 - idx if self.cert in transforms.REVERSE else idx)
            data[p.root].append(val)
        require(all(len(rows) == self.u for rows in data.values()), "stream_length")
        return [data[p] for p in bases]

    def search_step(self):
        (xs,) = self.streams(1)
        if self.cursor:
            require(bounds.available(self, self.origin), "cursor_start")
            self.cursor_base = self.inputs[0]
            self.inputs = [bounds.sub_pointer(self, self.cursor_base)]
            self.site["post_add"] = self.origin.token()
        delim = []
        if self.cert in BYTE_CLASSES:
            pred = z.Or(*self.predicates) if self.paths else self.conditions[0]
            keys = self.delimiters()
            if any(x.num is None for x in keys):
                require(1 <= len(keys) <= 4, "delimiter_count")
                self.cert = DELIM + str(len(keys))
            else:
                values = byte_class.members(pred, xs[0])
                if values == list(range(128, 256)):
                    self.cert = ASCII
                elif len(values) <= 4 and (self.catalog is None or
                                           DELIM + str(len(values)) in self.catalog):
                    self.cert = DELIM + str(len(values))
                    self.literal_args = [f"const:i8:{x}" for x in values]
                    hits = [z.Or(*[x == d for d in values]) for x in xs]
                else:
                    lut = byte_class.synthesize(values)
                    self.cert = byte_class.NIBBLE if len(lut) == 32 else byte_class.CLASS
                    self.literal_args = ["const_bytes:" + lut.hex()]
                    hits = [byte_class.matches(lut, x) for x in xs]
                if self.literal_args:
                    # Independent of the loop invariant, even if the entry
                    # path is infeasible. All 256 inputs are quantified.
                    self.proof.check(pred == hits[0], "byte_class_mismatch")
            self.site["cert"] = self.cert
        if self.cert == ASCII:
            hits = [z.UGE(x, 128) for x in xs]
        elif not self.literal_args:
            delim = self.delimiters()
            require(len(delim) == int(self.cert[-1]), "delimiter_count")
            hits = [z.Or(*[x == self.get(d) for d in delim]) for x in xs]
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

    def count_hits(self, xs, carry, update):
        # For an unrolled body propose P by making every lane equal and
        # setting the accumulator to zero. Check the original transition
        # below with independent bytes and an arbitrary 64-bit carry.
        needles = self.delimiters()
        if self.cert == COUNT and len(needles) == 1 and needles[0].local:
            self.args.extend(needles)
            return [x == self.get(needles[0]) for x in xs]
        same = [(carry, bv(0)), *((x, xs[0]) for x in xs[1:])]
        pred = z.simplify(z.substitute(update, *same) == len(xs))
        values = transforms.count_members(pred, xs[0])
        if len(values) == 1:
            self.cert = COUNT
            self.literal_args = [f"const:i8:{values[0]}"]
            hits = [x == values[0] for x in xs]
        else:
            lut = transforms.count_table(values)
            self.cert = COUNT_LUT
            self.literal_args = ["const_bytes:" + lut.hex()]
            hits = [byte_class.matches(lut, x) for x in xs]
        self.site["cert"] = self.cert
        self.proof.check(pred == hits[0], "count_predicate")
        return hits

    def reduce_step(self):
        ham = self.cert == HAM
        rows = self.streams(2 if ham else 1)
        acc = self.carry[0]
        total = self.env[acc]
        self.args = [*self.inputs, self.length]
        update = self.get(self.r.update[acc])
        if self.count:
            hits = self.count_hits(rows[0], total, update)
        for j, x in enumerate(rows[0]):
            if ham:
                total += z.ZeroExt(63, flag(x != rows[1][j]))
            elif self.count:
                total += z.ZeroExt(63, flag(hits[j]))
            elif self.cert == MAX:
                total = z.If(z.UGT(x, total), x, total)
            else:
                total += x
        if self.count:
            self.proof.check(update == total, "reduction_step")
        else:
            self.check(update == total, "reduction_step")
        self.total = total
        if self.cert == MAX:
            self.args.append(self.seed)
        elif self.seed.num != 0:
            # The rewriter adds in the result type (legacy u32 sums use
            # i32). All byte reductions and cursor adjustments use i64.
            require(self.seed.local and bounds.available(self, self.seed),
                    "post_add")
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
        if self.fp:
            return fp.prove(self)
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
            transforms.prove(self)
        require(all(bounds.available(self, v) for v in self.args), "argument_dominance")
        self.site["args"] = [v.token() for v in self.args] + self.literal_args
        if self.writes:
            pairs = []
            for src in self.inputs:
                if src is self.dst:
                    require(self.scan or self.cert in transforms.IN_PLACE, "aliased_output")
                elif not (src.op == self.dst.op == "param" and (src.noalias or self.dst.noalias)):
                    pairs.append(dict(a_ptr=self.dst.token(), b_ptr=src.token(),
                                      len=self.length.token(), elem_bytes=self.size))
            if pairs:
                self.site["disjoint_pairs"] = pairs

    def boolean(self, pairs):
        """Find one polarity for all incoming edges, then prove it again
        in the complete transition query, including the final miss."""
        require(self.search and self.proof.limit > 0, "exit_type")
        valid = []
        for v, lane in pairs:
            path = self.miss_path if lane is None else self.hit_paths[lane]
            valid.append((path, self.get(v) == int(lane is not None)))
        found = z.And(*[z.Implies(path, eq) for path, eq in valid])
        solver = z.SolverFor("QF_BV")
        solver.set(timeout=self.proof.limit)
        solver.add(z.Not(found))
        verdict = solver.check()
        require(verdict != z.unknown, "solver_unknown_or_timeout")
        if verdict == z.unsat:
            self.proof.check(found, "found_flag")
            return "$found"
        self.proof.check(z.And(*[z.Implies(path, z.Not(eq)) for path, eq in valid]),
                         "found_flag")
        return "$not_found"

    def binding(self, values, edges):
        pairs = [(x, lane) for x, (_, lane) in zip(values, edges)]
        if self.search and values[0].ty == "i1":
            return self.boolean(pairs)
        tokens = {self.result(x, lane) for x, lane in pairs}
        require(len(tokens) == 1, "inconsistent_exit")
        return tokens.pop()

    def result(self, v, lane):
        """Binding for one original incoming edge. Never substitute a loaded value."""
        self.path = self.domain if lane is not None else z.And(self.domain, self.k + self.u == self.n)
        if self.fused and lane is None:
            self.path = self.miss_path
        require(v.op != "load" or v.bb not in self.r.blocks, "loaded_value_escape")
        if self.fp and self.reduce:
            if v.ty == "i64" and any(v is self.r.update[p] for p in self.states):
                self.check(self.get(v) == self.n, "fp_exit_index")
                return self.length.token()
            require(v is self.r.update[self.carry[0]], "reduction_result")
            return "$result"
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
            if self.cursor:
                idx += self.get(self.origin)
            self.check(self.get(v) == idx, "index_result")
            if self.r.split and lane is None:
                return (self.absolute_end if self.cursor else self.length).token()
            return "$result"
        require(self.search and v.ty == "ptr", "exit_type")
        # Integer ordering alone does not identify the provenance of a
        # separately supplied pointer. Pass it through on a dedicated exit.
        if self.explicit_end and v is self.end:
            require(self.r.split and lane is None, "pointer_result_base")
            return v.token()
        if (v.op == "gep" and v.bb not in self.r.blocks and v not in self.env
                and (self.countdown or self.suffix)):
            p = lift(v, self.get, self.check)
        else:
            p = self.get(v)
        if self.cursor:
            require(p.root is self.cursor_base, "pointer_result_base")
            idx += self.get(self.origin)
        else:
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
                passthrough = (self.scan or self.transform or vals[0].null or
                               vals[0].ty == "i1" and vals[0].num is not None)
                if r.split and dst == r.normal:
                    passthrough |= vals[0].ty not in ("ptr", "i64", "i1")
                    passthrough |= (self.search and fn.blocks[dst][-1].op != "ret" and
                                    (vals[0].num is not None or vals[0] in self.inputs))
                if r.split and dst == r.hit and self.search and fn.blocks[dst][-1].op != "ret":
                    # Constants on a distinct error/status path are unchanged
                    # by splitting its edge. A merged exit still needs a proof.
                    passthrough |= vals[0].num is not None
                if external and passthrough:
                    require(bounds.available(self, vals[0]), "exit_dominance")
                    token = vals[0].token()
                else:
                    token = self.binding(vals, edges)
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
                        require(x.num == 0 or x is self.length or
                                self.cursor and x in (self.origin, self.absolute_end), "empty_result")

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
                    if (not possible and self.search and v.ty == "i1" and r.split
                            and fn.succ[r.hit] == [r.normal]
                            and set(fn.pred[r.normal]) == {r.hit, r.latch}
                            and all(p in r.blocks for p in fn.pred[r.hit])
                            and use not in fn.reachable(skip=r.normal)):
                        # A retained hit bridge rejoins the miss path. The
                        # downstream value requires a merge at BOTH exits.
                        edges = r.exits[r.hit] + r.exits[r.normal]
                        require(not any(fn.blocks[d][0].has_debug_records for d in r.exits),
                                "debug_merge")
                        token = self.binding([v] * len(edges), edges)
                        bindings[r.normal][v.local] = bindings[r.hit][v.local] = token
                        continue
                    require(len(possible) == 1 and v.local, "unbound_escape")
                    dst = possible[0]
                    # The current native builder positions a merge after
                    # leading debug records. LLVM forbids them on a PHI.
                    require(not fn.blocks[dst][0].has_debug_records, "debug_merge")
                    if v.ty == "i1":
                        # Handle direct flag consumers and PHI edges. Leave
                        # downstream arithmetic/select reconstruction closed.
                        require(user.op in ("phi", "br", "ret", "insertvalue") or user.bb == dst,
                                "unbound_escape")
                    edges = r.exits[dst]
                    bindings[dst][v.local] = self.binding([v] * len(edges), edges)
        # A validator can consume the result solely as a control-flow
        # decision. Never classify a trap/unreachable exit as a match.
        control_only = self.search and r.split and all(
            token.startswith("const:") for token in bindings[r.hit].values())
        if control_only:
            hit = fn.blocks[r.hit][-1]
            if hit.op == "ret" and hit.args and hit.args[0].ty in ("ptr", "i64"):
                for _, lane in r.exits[r.hit]:
                    self.result(hit.args[0], lane)
            require(all(fn.blocks[b][-1].op in ("br", "ret", "switch")
                        for b in r.exits), "abnormal_exit")
        elif self.search or self.checked or self.reduce:
            dst = r.hit if r.split else r.normal
            require(any(x in ("$result", "$result_ptr", "$found", "$not_found")
                        for x in bindings[dst].values()),
                    "missing_result")
        if self.cursor:
            require("$end_ptr" not in bindings[r.normal].values()
                    or r.split and "$result_ptr" in bindings[r.hit].values(), "pointer_coordinates")
        if self.cursor and not any(x in ("$result", "$result_ptr")
                                   for m in bindings.values() for x in m.values()):
            self.site.pop("post_add")
        if r.split:
            term = fn.blocks[r.normal][-1]
            if term.op == "ret" and term.args:
                value = term.args[0]
                if value.bb != r.normal and value.ty in ("i64", "ptr") and not value.null:
                    self.result(value, None)
            self.site.update(early_incoming=bindings[r.hit], normal_incoming=bindings[r.normal])
        else:
            self.site["incoming"] = bindings[r.normal]

    def run(self):
        if (self.cert == COUNT_LUT and len(self.r.phis) == 3 and self.r.dag
                and len(self.r.loads) == 1 and len(self.fn.succ[self.r.normal]) == 1):
            return transforms.switch_count(self)
        if self.cert.startswith(SCAN):
            if (self.stride == 4 and len(self.r.stores) > 1 and
                    any(v.ty == "<4 x i8>" for v in self.r.loads)
                    and any(x.op == "phi" and x.bb == self.r.pre for x in self.r.initial.values())):
                return chunks.vector_scan(self)
            if chunks.candidate(self):
                return chunks.prove(self)
            # Non-power-of-two chunk counts use the Euclidean remainder
            # invariant in extent(). A one-byte cursor works at any stride.
            if len(self.r.stores) not in (3, 6, 12, 24) or self.stride != 3:
                return horizontal.prove(self)
        self.shape()
        entry = None
        if self.suffix:
            # Entry is independent of the universal relative transition.
            # Defer both solvers until shape, effects and escapes pass.
            entry, self.proof = self.proof, Proof(self.proof.limit)
        self.induction()
        self.execute()
        self.specification()
        self.exits()
        # Predicate synthesis can change the proposed leaf, and cursor
        # matching can change the base. Check the final ABI operands only.
        if self.search and not page_safe(self.cert):
            bounds.require_dereferenceable(self, self.inputs[0], self.length)
        digest = self.r.digest(self.cert)
        factor = self.u // self.site["chunks"]
        entry_ms = 0
        if entry:
            # Keep address arithmetic out of the transition's bit blast.
            # The two UNSAT queries share the original solver budget.
            entry_ms = entry.prove(digest, factor)["z3_ms"]
            self.proof.limit = int(self.proof.limit - entry_ms)
        self.site["tv_proof"] = self.proof.prove(digest, factor)
        if self.fp:
            require(self.site["tv_proof"]["solver"] in ("bitwuzla", "both", "bitwuzla+z3"), "fp_requires_bitwuzla")
            self.site["tv_proof"]["fp_policy"] = self.fp_policy
        self.site["tv_proof"]["z3_ms"] = round(self.site["tv_proof"]["z3_ms"] + entry_ms, 3)
        return self.site

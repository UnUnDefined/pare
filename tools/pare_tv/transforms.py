"""Byte-wise contracts. The scanner supplies hints, never table contents."""
import z3 as z

from . import bounds, byte_class
from .bv import PURE, bv, flag
from .llvm import Reject, require

UPPER = "lut:ascii_to_upper"
DNA = "lut:dna_revcomp"
REV = "lut:iupac_revcomp_u8"
# Model-only until matching leaves exist in the checked catalog.
LOWER = "lut:ascii_to_lower"
REVERSE_BYTES = "bytes:reverse_bytes"
IN_PLACE = (UPPER, LOWER)
REVERSE = (DNA, REV, REVERSE_BYTES)
ABIS = {
    LOWER: (["*mut u8", "usize"], ""),
    REVERSE_BYTES: (["*const u8", "*mut u8", "usize"], ""),
    UPPER: (["*mut u8", "usize"], ""),
    DNA: (["*mut u8", "*const u8", "usize"], ""),
    REV: (["*const u8", "*mut u8", "usize"], ""),
}

# The DNA contract folds both cases and maps U to A. The other contract
# preserves case and leaves U unchanged. Both preserve all unlisted bytes.
_BASES = b"ACGTUMRWSYKVHDBN"
TABLES = {
    DNA: bytes.maketrans(_BASES + _BASES.lower(), b"TGCAAKYWSRMBDHVN" * 2),
    REV: bytes.maketrans(b"AGCTYRWSKMDVHBNagctyrwskmdvhbn", b"TCGARYWSMKHBDVNtcgarywsmkhbdvn"),
}


def prove(tv):
    (xs,) = tv.streams(1)
    src, dst = tv.inputs[0], tv.dst
    if tv.cert in IN_PLACE:
        require(src is dst, "in_place_only")
        tv.args = [dst, tv.length]
    else:
        require(src is not dst, "aliased_output")
        tv.args = [dst, src, tv.length] if tv.cert == DNA else [src, dst, tv.length]

    for j, x in enumerate(xs):
        if tv.cert in IN_PLACE:
            # Both streams have already proved index k+j. An unrolled
            # iteration must read each lane before its own first write.
            require(tv.reads[j][2] <= j, "read_after_write")
            lo = 97 if tv.cert == UPPER else 65
            want = z.If(z.And(z.UGE(x, lo), z.ULE(x, lo + 25)), x ^ bv(32, 8), x)
        elif tv.cert == REVERSE_BYTES:
            want = x
        else:
            want = byte_class.select(TABLES[tv.cert], x)
        # No path assumptions: the loaded byte and all other inputs are free.
        tv.proof.check(tv.writes[j][1] == want, "transform_mismatch")


def count_members(predicate, byte):
    """Full sweeps have no early-exit density penalty."""
    try:
        return byte_class.members(predicate, byte)
    except Reject as exc:
        if str(exc) != "high_hit_density":
            raise
        excluded = set(byte_class.members(z.Not(predicate), byte))
        return [b for b in range(256) if b not in excluded]


def count_table(values):
    # Mirror the scanner's optional transpose. Both layouts are checked
    # against the original predicate before they can leave the validator.
    table = byte_class.synthesize(values)
    if len(table) == 64:
        columns = byte_class.synthesize([(b & 15) * 16 + (b >> 4) for b in values])
        table = columns[16:] + columns[:16]
    require(len(table) == 32, "count_lut_planes")
    return table


def switch_count(tv):
    """Compose a peeled first byte, a short prefix and a switch per unrolled lane.

    Redirect the join -> main edge. The first byte and the prefix still
    execute. Their loads can be replayed because nothing writes or calls
    between the first load and the end of the sweep. The fast result thus
    replaces the entire count, not just the unrolled suffix.
    """
    r, fn = tv.r, tv.fn
    pre, join = r.pre, r.normal
    require(not r.early and not r.stores and len(r.order) == 3 and
            set(fn.pred[r.head]) == {pre, r.latch} and fn.succ[pre] == [join, r.head] and
            set(fn.pred[join]) == {pre, r.latch} and
            len(fn.succ[join]) == 1 and [v.op for v in fn.blocks[join]] == ["phi", "phi", "br"],
            "count_partition")
    head, = fn.succ[join]
    require(head not in r.blocks | {pre, join}, "count_partition")
    first, acc, index = r.phis
    require(first.ty == "ptr" and acc.ty == index.ty == "i64" and r.initial[index].num == 0,
            "count_initial")
    start = r.initial[first]
    require(start.op == "gep" and len(start.args) == 2 and start.scale == 1
            and start.args[1].num == 1, "count_first")
    base = start.args[0]
    require(base.local and bounds.available(tv, base), "count_base")
    byte = z.BitVec("input_byte", 8)
    prefix = fn.blocks[pre]
    loads = [v for v in prefix if v.op == "load" and v.ty == "i8" and v.args[0] is base]
    require(len(loads) == 1, "count_first")
    load, = loads
    load.memory_check()
    require(all(v.op in PURE and v.op != "call" for v in prefix[prefix.index(load)+1:-1]),
            "count_effect")
    entry = bounds.Entry(tv)
    entry.env[load] = byte
    seed = entry.get(r.initial[acc])
    table = count_table(count_members(seed == 1, byte))
    hit = byte_class.matches(table, byte)
    tv.proof.check(seed == z.ZeroExt(63, flag(hit)), "count_first")

    def lane(block, ptr, state, root, offset):
        """Require the complete load/switch, increment and merge diamond."""
        value, switch = fn.blocks[block][-2:]
        require(value.op == "load" and value.ty == "i8" and value.args[0] is ptr and
                switch.op == "switch" and switch.args[0] is value, "count_lane")
        value.memory_check()
        require(2 <= len(fn.succ[block]) <= 257, "count_edges")
        merge, taken, *others = fn.succ[block]
        require(merge != taken and all(b == taken for b in others)
                and fn.succ[taken] == [merge] and set(fn.pred[taken]) == {block}
                and set(fn.pred[merge]) == {block, taken}, "count_edges")
        require(len(fn.blocks[taken]) == 2 and len(fn.blocks[merge]) >= 2, "count_edges")
        inc, jump = fn.blocks[taken]
        result, step = fn.blocks[merge][:2]
        require(jump.op == "br" and inc.op == "add" and inc.args[0] is state and
                inc.args[1].num == 1 and result.op == "phi" and
                result.incoming == {block: state, taken: inc}, "count_increment")
        require(step.op == "gep" and len(step.args) == 2 and step.args[0] is root
                and step.scale == 1 and step.args[1].num == offset, "count_address")
        cases = [c.num for c in switch.cases]
        require(all(c is not None for c in cases), "count_switch")
        tv.proof.check(z.Or(*[byte == c for c in cases]) == hit, "count_switch")
        return taken, merge, result, step

    taken, latch, result, step = lane(r.head, first, acc, first, 1)
    require([r.head, taken, latch] == r.order and len(fn.blocks[r.head]) == 5
            and r.update[first] is step and r.update[acc] is result, "count_transfer")
    require(len(fn.blocks[latch]) == 5, "count_prefix_latch")
    inc, cmp, br = fn.blocks[latch][2:]
    require(inc.op == "add" and inc.args[0] is index and inc.args[1].num == 1
            and r.update[index] is inc and cmp.op == "icmp" and cmp.pred == "eq"
            and cmp.args[0] is inc and br.args[0] is cmp and fn.succ[latch] == [join, r.head],
            "count_prefix_latch")
    rem = entry.get(cmp.args[1])
    tv.proof.check(r.branch(pre, join, entry.get) == (rem == 0), "count_dispatch")
    cursor, carry = fn.blocks[join][:2]
    require(cursor.incoming == {pre: start, latch: step} and
            carry.incoming == {pre: r.initial[acc], latch: result}, "count_transfer")

    # Each accepted diamond reads root[j], adds exactly its own P(byte),
    # and hands root+j+1 to the next. No other instructions are skipped.
    require(len(fn.blocks[head]) == 4, "count_main")
    ptr, state, _, _ = fn.blocks[head]
    require(ptr.op == state.op == "phi" and ptr.ty == "ptr" and state.ty == "i64",
            "count_main")
    block, arg, total = head, ptr, state
    main = [head]
    for width in range(1, 9):
        taken, block, total, arg = lane(block, arg, total, ptr, width)
        main.extend((taken, block))
        require(len(fn.blocks[block]) == 4, "count_lane")
        if fn.blocks[block][-1].op == "br":
            break
    require(width in (2, 4, 8) and len(set(main)) == len(main)
            and not set(main).intersection(r.blocks | {pre, join}), "count_unroll")
    cmp, br = fn.blocks[block][2:]
    require(cmp.op == "icmp" and cmp.pred == "eq" and cmp.args[0] is arg and
            br.op == "br" and len(fn.succ[block]) == 2 and br.args[0] is cmp and
            fn.succ[block][1] == head and
            ptr.incoming == {join: cursor, block: arg} and
            state.incoming == {join: carry, block: total}, "count_main_latch")
    end = cmp.args[1]
    require(end.op == "gep" and len(end.args) == 2 and end.scale == 1 and
            end.args[0] is base and end.args[1].ty == "i64" and end.args[1].local
            and bounds.available(tv, end), "count_end")
    length = end.args[1]
    require(not tv.tiny_guard(length), "tiny_trip_count")
    n = entry.get(length)
    fast = z.UGE(n, tv.site["threshold"])
    # On the fast edge, 1 + rem leaves a positive multiple of width.
    # The suffix decreases by width until the exact end pointer is reached.
    k = tv.k
    tv.proof.check(z.Implies(fast, z.And(z.ULT(rem, width), z.ULT(rem + 1, n),
                   (n - 1 - rem) & (width - 1) == 0)), "count_partition")
    remaining = n - k
    tv.proof.check(z.Implies(z.And(z.ULT(k, n), remaining & (width - 1) == 0),
                   z.And(z.ULE(k + width, n), z.UGT(k + width, k),
                         (n - (k + width)) & (width - 1) == 0)), "count_stride")
    exit_bb = fn.succ[block][0]
    require(fn.pred[exit_bb] == [block] and fn.blocks[exit_bb][0].op != "phi"
            and not fn.blocks[exit_bb][0].has_debug_records, "count_exit")
    external = [(v, user) for b in main for v in fn.blocks[b]
                for user, _ in fn.users[v] if user.bb not in main]
    require(external and all(v is total and user.bb == exit_bb for v, user in external),
            "count_escape")
    r.blocks.update([join, *main])
    r.order.extend([join, *main])
    tv.site.update(preheader=join, header=head, exit=exit_bb,
                   args=[base.token(), length.token(), "const_bytes:" + table.hex()],
                   incoming={total.token(): "$result"},
                   tv_proof=tv.proof.prove(r.digest(tv.cert), width))
    return tv.site

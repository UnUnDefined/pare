"""Which of the proved candidates go into the plan. Blueprint, sections 3.2 and 3.3.

Every candidate is right, and that is no question here. The question is whether it pays, and what happens when two of them want one loop:

  1. gates       five of them. A kernel that fails one is out, however good it is otherwise
  2. slots       one winner for each (function, hook, header). Up to four `seq_parser_run` that read the same byte count as one
  3. nesting     when a loop is replaced, nothing inside it is touched
  4. crowds      all `seq_scan` of a function share one budget of bytes in line, and those that save the most get it, see `SCANS_MAX`
  5. hints       a function gets kernels or hints, not both: a hint changes the code, and the plugin puts a kernel only into the very code that
                 it was proved for. Which of the two is weighed for the function as a whole, see `keeps_kernels`. A second version of a loop
                 competes with the kernels for it

`arbitrate` decides, `make_plan` writes the winners down, `write` makes evis_plan.json and evis_plan.proofs.json. Nothing here depends on the
order in which candidates come in.
"""
import contextvars
import json
from dataclasses import dataclass, field

from evis_opt import plan_schema
from evis_opt.types import ACCEPTED, DUPLICATE, INSIDE, LOST, OUTER, REJECTED, REQUIRES, ArbiterDecision, ArbiterResult, Gate

STEADY_MIN, STEADY_NESTED = 1.5, 2.0       # how much cheaper a turn has to get, and in a loop within a loop
STEADY_NESTED_OUTLINED = 1.75              # the same if the outer loop hardly notices the kernel, see `needed_speedup`
FEWEST_TURNS = 16                          # no kernel is entered with fewer turns left
HEAVY_ENTRY, HEAVY_TURNS = 24, 32          # an entry that costs more than the first needs at least the second
BITBUF_MIN_BYTES, BITBUF_MAX_ENTRY = 3, 36 # one-shot <=8-byte refill: runtime need_bytes>=3 check and one-shot entry budget
PEEL = 8                                   # turns as before in front of a kernel whose loop may end early
SHORT_EXIT, SHORT_EXIT_NESTED = 12, 10     # what a run may pay that ends within these turns
INLINE_FREE, INLINE_HALF, HELPER_HALF = 128, 512, 4096  # bytes, see `size_factor`: that many in the function cost nothing, and so many more, or so many in a helper, halve the gain
COPIES_MAX = 1620                          # bytes of peeled turns, which stay in line whatever is outlined. LLVM at -O3 peels no further than to 300 instructions with the
                                           # loop itself: that leaves 270 for nine copies, of `adapters.BYTES_PER_INSTRUCTION` each
# The same number for all `seq_scan` of one function together. LLVM asks loop by loop, but a state machine with a small loop in each of its states has two dozen of them: nearly 200
# copies of a turn in one function, for loops of which each looks fine by itself. The most that a function in the open corpora has a use for is 1248 bytes, four scans of a JSON writer.
SCANS_MAX = COPIES_MAX
CHEAP_EXIT = 2                             # one test of the length and its branch
SECOND_BOUND = 3                           # another counter that can end the loop: a subtraction, and the smaller one of two
CLEAN_UP = 1                               # vzeroupper. A kernel in line leaves one on the ways out of its function, also for calls that never came near the loop. A helper has its own
PUSH = 2                                   # aligning the stack for a call and putting it back, in a function that made none
IDLE_MIN, STATES_MIN = 64, 2               # parsers and `seq_scan`: bytes skipped. And parsers: branchy states replaced
# and when they try again. A try that skips fewer than `long` bytes is the last one until the loop begins anew. After a longer one the loop makes `again` turns as
# before and then comes back to the gate. So whoever fails pays once, and everybody else has skipped so many bytes for each try.
# A kernel that keeps count of what its tries bring (`has_runtime_backoff`) waits longer after each one that failed, so it may come back at once, and after a run of any length.
AGAIN_MIN, LONG_MIN = 8, 16
AGAIN_MIN_BACKOFF = 1
# seq_subset_scan: bytes skipped. Few are enough where the test for them is short: a range, up to three bytes that stop it, one table of nibbles, the sign. With a longer one
# it takes as many as for a parser, and for the same reason: a small set makes short tokens, and those end before the search has paid for its entry.
IDLE_SHORT_TEST, IDLE_LONG_TEST, SHORT_TESTS = 10, IDLE_MIN, {"range", "eq1", "eq2", "eq3", "nib", "sign"}
SCAN_PEEL = 4                              # and turns as before in front of it if data can end the loop. A short text is a token there, not a short input
SCORE_CAP, VERSION_BAR = 16.0, 2.0         # a kernel that scores less than the second leaves the loop to `hints:version`
# Kernels or hints? Uops that a hint takes out of its block each time that runs: a test with its branch, half a load, a mask. By count, not measured. And the score that the best
# kernel of a function needs to drive out its hints if nobody knows how often anything runs.
REMOVED = {"edge": 1, "bit": 1, "table": 2, "version": 2}
KERNEL_BEATS_HINTS_MIN = 4.0

BEATS_LLVM = {"vec_pixel", "seq_hex_decode", "seq_hex_encode", "seq_crc_fold", "seq_crc32c", "seq_crc32c_step", "seq_adler4"}  # even where LLVM vectorizes
# The first is preferred to the second whatever the scores say: it knows more about the loop.
SPECIAL = {"seq_hex_decode": {"vec_lanes"}, "seq_hex_encode": {"vec_lanes"}, "vec_pixel": {"vec_lanes"}}
# These look at the number of turns before anything else, so that a short input pays for that test only, see `most_in_front`. In exchange nothing is peeled. The
# one exception is seq_subset_scan in a loop that data can end: the number of turns that are left does not say there that the text is long.
LENGTH_FIRST = ("seq_varint_decode", "vec_dynout", "vec_dyn_copy", "seq_subset_scan", "vec_lanes", "seq_vec_prefix")
# TIE_BREAK is a part of the file format, and the plugin compares it word for word. A kind that came later gets its place here.
_ORDER = (*plan_schema.TIE_BREAK[:2], "seq_crc32c_step", *plan_schema.TIE_BREAK[2:])
_RANK = {k: i for i, k in enumerate(_ORDER)}


def needed_turns(cost):
    """The number of turns from which the kernel may run: twice what earns back its entry, and never fewer than 16"""
    return max(cost.min_turns, 2 * cost.breakeven, FEWEST_TURNS)


def least_turns(c):
    """`needed_turns`. For a loop that is taken apart the number of its planner: a turn as before is worth more than the whole entry, and runs of a dozen turns are what such loops get"""
    return max(c.cost.min_turns, 2 * c.cost.breakeven) if "fission" in c.params else needed_turns(c.cost)


def inline_bytes(cost):
    """What the kernel adds to the function itself. If nobody says it, `code_size_bytes` does, except for an outlined kernel without copies of a turn: there it is the size of the helper"""
    if cost.inline_bytes is not None:
        return cost.inline_bytes
    return 0 if cost.outlined and not cost.peel_turns else cost.code_size_bytes


def inline_factor(cost):
    return 1.0 / (1.0 + max(0, inline_bytes(cost) - INLINE_FREE) / INLINE_HALF)


def size_factor(cost):
    """How much of the gain is left once the code has grown. What stands in the function pushes other loops out of the cache of decoded instructions, and registers of
    theirs to the stack. What stands in a helper only takes its place in the cache. No size is too much by itself: a larger kernel has to be so much faster."""
    return inline_factor(cost) / (1.0 + cost.helper_bytes / HELPER_HALF)


def score(cost):
    return min(cost.steady, SCORE_CAP) / (1 + cost.entry_overhead_uops / 32.0) * size_factor(cost)


def push(cost, loop):
    """Uops that the function pays for making a call at all. It pays them once, however often it gets to the kernel, so they are no reason to refuse one"""
    return PUSH if cost.outlined and loop.is_leaf else 0


def compacts(c):
    """Does the kernel put the elements next to each other that data wants to keep? 13 times as fast if that is half of them, and slower than before if it is one in twenty"""
    moved = c.params.get("dynout")
    return isinstance(moved, dict) and moved.get("mode") == "compact" or "walker" in c.params and bool(c.evidence.get("cursors"))


def is_partition(c):
    """Branch-free masked-store partition kernel: replaces an already-unrolled multi-step scalar partition with a single length-first check."""
    moved = c.params.get("dynout")
    return isinstance(moved, dict) and moved.get("mode") == "partition"


def blind(c):
    """Such a kernel, and nothing in it notices that data keeps few elements. No loop gets it, however fast it is on paper."""
    return compacts(c) and not c.cost.has_runtime_backoff


def needed_speedup(cost, loop):
    """In a loop within a loop everything around the kernel is paid again and again, and the registers of the outer loop are at stake: twice as fast, or
    it is not worth it. Less will do if there is little to pay: the kernel is a function of its own, data does not end the loop, so nobody
    enters in vain, and a run that is too short is found out by one test."""
    if loop.depth < 2:
        return STEADY_MIN
    calm = cost.outlined and not loop.data_dependent_exit and cost.short_exit_uops is not None and cost.short_exit_uops <= CHEAP_EXIT + push(cost, loop)
    return STEADY_NESTED_OUTLINED if calm else STEADY_NESTED


def most_in_front(c):
    """Uops that a kernel of LENGTH_FIRST may ask of an input that is too short for it. One test is always allowed. More than that is fine where a turn is expensive:
    half of what a single turn costs, and never more than any other short run may pay. Texts are short more often than not and a turn of them is cheap, so a scan
    gets one test, and what it takes to find the smaller one of two lengths: the end of a slice and that of its output, say. A third one is too much."""
    if c.plan_kind == "seq_subset_scan":
        return CHEAP_EXIT + SECOND_BOUND + push(c.cost, c.loop)
    return max(CHEAP_EXIT, min(c.cost.scalar_uops_per_turn / 2, SHORT_EXIT_NESTED if c.loop.depth >= 2 else SHORT_EXIT))


def short_exit_uops_of(c):
    """Honest short-exit uop cost for a candidate. `seq_vec_prefix` always emits a single raw-length branch first
    (CHEAP_EXIT = 2 uops, plus PUSH when outlining forces stack alignment in a leaf function) even when its planner
    leaves `short_exit_uops` unset."""
    if c.cost.short_exit_uops is not None:
        return c.cost.short_exit_uops
    if c.plan_kind == "seq_vec_prefix":
        return CHEAP_EXIT + (PUSH if c.loop.is_leaf else 0)
    return None


def one_test(c):
    """Does a run that is too short pay what `short_exit_uops` says, and not the whole entry? So it is if the number of turns is asked for before anything else.
    A reduction in a loop within a loop has to do that with one test: there are loops over a handful of elements in hot functions, and what comes before the
    test (the length of a slice, divided by the size of its elements) is as much as such a loop has to do (fst: `Node::new`, 4.3% more instructions)."""
    cost, loop = c.cost, c.loop
    if c.plan_kind == "vec_lanes":
        if "reductions" in c.params and loop.depth >= 2 and (cost.short_exit_uops is None or cost.short_exit_uops > CHEAP_EXIT):
            return False
        return cost.short_exit_uops is not None
    if c.plan_kind in LENGTH_FIRST:
        return True
    if c.plan_kind == "seq_bitbuf_refill":
        return cost.short_exit_uops is not None
    if loop.data_dependent_exit or cost.min_turns < FEWEST_TURNS or cost.short_exit_uops is None:
        return False
    return "reductions" not in c.params or loop.depth < 2 or cost.short_exit_uops <= CHEAP_EXIT


def heavy_entry(c):
    """Uops from which on an entry is only worth it for `HEAVY_TURNS` turns. A reduction in line gets no more than a short run may pay: it has to put its lanes together
    again behind the loop, each time, and it stands in functions that fold a handful of elements and are called from hot loops. `depth` does not see those: it only
    counts the loops of the function itself (4 lanes: an entry of 19 uops for 16 turns)."""
    if "fission" in c.params:  # not for a handful of cheap turns: one of these is 100 to 250 uops
        return max(HEAVY_ENTRY, c.cost.scalar_uops_per_turn)
    return SHORT_EXIT if "reductions" in c.params and not c.cost.outlined else HEAVY_ENTRY


def length_first(c):
    """What is wrong with a kernel of LENGTH_FIRST"""
    cost, loop, most = c.cost, c.loop, most_in_front(c)
    short = short_exit_uops_of(c)
    if c.plan_kind == "vec_lanes":
        if short is not None and short > most:
            yield f"a short input pays {short:g} uops, {most:g} allowed"
        if loop.data_dependent_exit:
            if short is not None and cost.peel_turns == 0:
                if cost.entry_overhead_uops > SHORT_EXIT:  # a long input, and it ends at once all the same
                    yield f"data may end the loop at once, after an entry of {cost.entry_overhead_uops:g} uops"
            else:
                if cost.peel_turns < PEEL:
                    yield f"data may end the loop at once, and only {cost.peel_turns} turns are peeled"
                if cost.short_exit > SHORT_EXIT:
                    yield f"a short run pays {cost.short_exit:g} uops"
        return
    if short is None or short > most:
        yield f"a short input pays {'an unknown number of' if short is None else format(short, 'g')} uops, {most:g} allowed"
    if c.plan_kind == "seq_subset_scan":
        need = IDLE_SHORT_TEST if c.params.get("class") in SHORT_TESTS else IDLE_LONG_TEST
        if not cost.outlined:
            yield "the scan is not a function of its own"
        if loop.idle_bytes is None or loop.idle_bytes < need:
            yield f"{loop.idle_bytes if loop.idle_bytes is not None else 'an unknown number of'} bytes are skipped, {need} needed"
        if loop.data_dependent_exit and cost.peel_turns < SCAN_PEEL:
            yield f"data may end the loop at once, and only {cost.peel_turns} turns are peeled"
    elif loop.data_dependent_exit and cost.entry_overhead_uops > SHORT_EXIT:  # a long input, and it ends at once all the same
        yield f"data may end the loop at once, after an entry of {cost.entry_overhead_uops:g} uops"


def turns_measured(loop):
    """How many turns a run makes on average, or None if nobody has counted. Without a profile the numbers of LLVM say about 16 for every loop, and that is no reason for anything."""
    if not loop.has_pgo or loop.backedge_ppm is None:
        return None
    return 1e6 / max(1, 10**6 - loop.backedge_ppm)


def narrow(c):
    """What is wrong with a search that skips only few of the 256 values, or None. Numbers, white space, a row of dashes: what a small set can skip is short, and it ends in the turns
    in front of the kernel or right behind them. So all that such a kernel leaves behind is 8 copies of a turn, a test and a call in a function that is no faster for it.
    Two things speak for it all the same: no byte ends the loop (it is a fold over all of its input), or a profile has seen that runs are long enough to earn the entry back."""
    loop = c.loop
    if not loop.data_dependent_exit or loop.idle_bytes is not None and loop.idle_bytes >= IDLE_MIN:
        return None
    seen, need = turns_measured(loop), c.cost.peel_turns + needed_turns(c.cost)
    if seen is not None and seen >= need:
        return None
    return (f"{loop.idle_bytes if loop.idle_bytes is not None else 'an unknown number of'} bytes are skipped, {IDLE_MIN} needed"
            + (f", or runs of {need} turns, and a profile has seen {seen:.0f}" if seen is not None else ""))


def off_the_way(c):
    """What is wrong with a search in line if its loop is in a corner of the function, or None. Then all calls pay for what few of them have a use for: one case of a `switch` that
    measures a string, say (nanopb: `encode_basic_field`, a loop in one of a hundred calls by LLVM's guess, 3% more instructions). A run that is just long enough saves as much as
    the entry costs (`needed_turns`), and that has to be more than what all calls pay until one gets here. The guess about the number of turns has no say, so this is not `kernel_gain`.
    Behind a call the search is a function of its own, and nobody else notices it."""
    often = None if c.cost.outlined else c.loop.entry_freq_milli
    if often is None or often * c.cost.entry_overhead_uops / 1000 > CLEAN_UP:
        return None
    return f"1000 calls of the function get to this loop {often:.0f} times, and its vector code in line costs every call {CLEAN_UP} uop"


def peeled_bytes(c):
    """What COPIES_MAX is about: the bytes of the turns in front of a kernel. A parser has `again` more of them behind a run, and only who has just skipped `long` bytes gets
    there. Those are left to `size_factor` (csv_core: `read_field`, 8 and 8 copies with 1776 bytes, takes 0.55 of the time)."""
    behind = c.params.get("again") if c.plan_kind in ("seq_parser_run", "seq_parser_bits") else 0
    peel = c.cost.peel_turns
    return inline_bytes(c.cost) * peel // (peel + (behind if type(behind) is int and behind > 0 else 0)) if peel else 0


def gates(c):
    """The five gates, each with its numbers. All are asked, so that the record says everything that is wrong."""
    cost, loop, kind, out = c.cost, c.loop, c.plan_kind, []
    nested = loop.depth >= 2

    least = STEADY_NESTED_OUTLINED if is_partition(c) and loop.depth >= 2 else needed_speedup(cost, loop)
    ok = cost.steady >= least or cost.beats_llvm_vec_measured
    unseen = blind(c)
    out.append(Gate("steady_state", ok and not unseen, f"{cost.steady:.2f}x per turn, {least}x needed" + (", measured to beat LLVM" if cost.beats_llvm_vec_measured else "")
                    + (", but slower than before where data keeps few elements, and nothing in the kernel notices that" if unseen else "")))

    short_eff = short_exit_uops_of(c)
    nested_short = short_eff if one_test(c) and short_eff is not None else cost.short_exit
    if kind == "seq_bitbuf_refill":
        max_possible = 7 if c.params.get("form") == "msb_skew" else 8
        turns, why = max(BITBUF_MIN_BYTES, cost.breakeven), []
        if loop.max_turns is not None and loop.max_turns < turns:
            why.append(f"the loop never makes more than {loop.max_turns} turns")
        if cost.breakeven > max_possible:
            why.append(f"one-shot refill needs {cost.breakeven} turns to earn back {cost.entry_overhead_uops:g} uops, at most {max_possible} possible")
        if cost.entry_overhead_uops > BITBUF_MAX_ENTRY:
            why.append(f"an entry of {cost.entry_overhead_uops:g} uops exceeds one-shot bitbuf budget of {BITBUF_MAX_ENTRY} uops")
        if nested and nested_short > SHORT_EXIT_NESTED:
            why.append(f"an entry guard of {nested_short:g} uops for every turn of the outer loop")
        out.append(Gate("breakeven", not why, "; ".join(why) or f"one-shot refill: {turns}..{max_possible} bytes, {cost.breakeven} earn back {cost.entry_overhead_uops:g} uops"))
    elif kind == "seq_bitclosed":
        why = []
        if cost.entry_overhead_uops > 16:
            why.append(f"closed-form entry of {cost.entry_overhead_uops:g} uops exceeds 16 uop budget")
        if nested and nested_short > SHORT_EXIT_NESTED:
            why.append(f"an entry guard of {nested_short:g} uops for every turn of the outer loop")
        out.append(Gate("breakeven", not why, "; ".join(why) or f"O(1) closed-form bit-manipulation ({cost.entry_overhead_uops:g} uops total)"))
    else:
        turns, why = least_turns(c), []
        if loop.max_turns is not None and loop.max_turns < turns:
            why.append(f"the loop never makes more than {loop.max_turns} turns")
        if cost.entry_overhead_uops > heavy_entry(c) and turns < HEAVY_TURNS:
            why.append(f"an entry of {cost.entry_overhead_uops:g} uops is too much for {turns} turns")
        if cost.entry_overhead_uops > HEAVY_ENTRY and nested and cost.peel_turns < PEEL and nested_short > SHORT_EXIT_NESTED:
            why.append(f"an entry of {cost.entry_overhead_uops:g} uops for every turn of the outer loop, and nothing peeled")
        if kind == "seq_scan" and (dear := off_the_way(c)):
            why.append(dear)
        out.append(Gate("breakeven", not why, "; ".join(why) or f"{turns} turns needed, {cost.breakeven} earn back the entry of {cost.entry_overhead_uops:g} uops"))

    why = list(length_first(c)) if kind in LENGTH_FIRST else []
    if loop.data_dependent_exit and kind not in LENGTH_FIRST and kind != "seq_bitclosed":
        if cost.peel_turns < PEEL:
            why.append(f"data may end the loop at once, and only {cost.peel_turns} turns are peeled")
        if cost.short_exit > SHORT_EXIT:
            why.append(f"a short run pays {cost.short_exit:g} uops")
    if nested and nested_short > SHORT_EXIT_NESTED:
        why.append(f"in a loop within a loop a short run pays {nested_short:g} uops")
    if kind == "seq_scan" and (few := narrow(c)):
        why.append(few)
    if kind in ("seq_parser_run", "seq_parser_bits"):
        if loop.idle_bytes is None or loop.idle_bytes < IDLE_MIN:
            why.append(f"{loop.idle_bytes if loop.idle_bytes is not None else 'an unknown number of'} bytes are skipped, {IDLE_MIN} needed")
        again, long, some = c.params.get("again"), c.params.get("long"), AGAIN_MIN_BACKOFF if cost.has_runtime_backoff else AGAIN_MIN
        if type(again) is not int or again < some:
            why.append(f"{again if type(again) is int else 'an unknown number of'} turns between two tries, {some} needed")
        if not cost.has_runtime_backoff and (type(long) is not int or long < LONG_MIN):
            why.append(f"another try after {long if type(long) is int else 'an unknown number of'} bytes that were skipped, {LONG_MIN} needed")
    if kind == "seq_parser_bits" and (loop.states_replaced or 0) < STATES_MIN:
        why.append(f"{loop.states_replaced or 0} states with branches are replaced, {STATES_MIN} needed")
    out.append(Gate("short_runs", not why, "; ".join(why) or "short runs are as fast as before"))

    # Only a kernel that is fast enough by itself can be too large. The helper of a calm one (`needed_speedup`) is left out here: its 1.75 was found with such a helper in the
    # program (biguint: 1.83x per turn, 327 bytes), so its size is in that number already. The score has it all the same.
    inline, left = inline_bytes(cost), min(cost.steady, SCORE_CAP) * (inline_factor(cost) if least == STEADY_NESTED_OUTLINED else size_factor(cost))
    slowed = False if is_partition(c) else cost.steady >= least > left
    many = (inline if is_partition(c) else peeled_bytes(c)) > COPIES_MAX
    size = f"{inline} bytes in line{f' for {cost.peel_turns} copies of a turn' if cost.peel_turns else ''}{f' and {cost.helper_bytes} in a helper' if cost.helper_bytes else ''}"
    size += f" in a function with {loop.function_loops} loop{'s' * (loop.function_loops > 1)}: {left:.2f}x are left of {min(cost.steady, SCORE_CAP):.2f}x"
    out.append(Gate("code_size", loop.function_loops < 2 or not (slowed or many), size + (f", {least}x needed" if slowed else "") + (f", {COPIES_MAX} bytes at most" if many else "")))

    taken = loop.llvm_vectorized and kind not in BEATS_LLVM and not (kind == "vec_lanes" and loop.tables)
    out.append(Gate("llvm_vectorized", not taken, "LLVM makes vector code of this loop by itself" if taken else "LLVM leaves it scalar" if not loop.llvm_vectorized else "vector code of LLVM is known to be slower here"))
    return tuple(out)


def _text(params):
    return plan_schema.canonical_json(params, skip_top_key=None)


def kernel_gain(c):
    """Uops that a kernel saves in one call of its function, or None if nobody knows how often its loop runs. The number of turns is LLVM's guess unless there is a profile, so
    this is for comparing with something in the same function, and for nothing else."""
    cost, loop = c.cost, c.loop
    if loop.entry_freq_milli is None:
        return None
    return (loop.header_freq_milli * (cost.scalar - cost.kernel_uops_per_turn) * size_factor(cost) - loop.entry_freq_milli * cost.entry_overhead_uops) / 1000


def hint_gain(c):
    """The same for a hint. One that stands in no loop runs once, and so does one in a loop that nobody knows anything about."""
    often = c.loop.header_freq_milli if c.loop is not None else None
    return REMOVED[c.kind] * (1000 if often is None else often) / 1000


def keeps_kernels(kernels, hints):
    """(whether a function is better off with its kernels than with its hints, why). It cannot have both. `hints`: those of one module"""
    gains = [kernel_gain(c) for c in kernels]
    if None in gains:
        best = max(score(c.cost) for c in kernels)
        return best >= KERNEL_BEATS_HINTS_MIN, f"the best kernel scores {best:.2f}, {KERNEL_BEATS_HINTS_MIN:g} needed to do without {len(hints)} hints"
    a, b = sum(gains), sum(map(hint_gain, hints))
    return a > b, f"the kernels save {a:.1f} uops in a call of the function, and {len(hints)} hints {b:.1f}"


class _Round:
    def __init__(self, candidates):
        self.all = list(candidates)
        self.said = {}  # index -> decision
        self.gates = {i: gates(c) for i, c in enumerate(self.all) if c.replaces}
        self.score = {i: score(self.all[i].cost) for i in self.gates}

    def say(self, i, verdict, reason, winner=None):
        c = self.all[i]
        turns = (c.cost.min_turns if c.plan_kind in ("seq_bitbuf_refill", "seq_bitclosed") else least_turns(c)) if i in self.gates else None
        self.said[i] = ArbiterDecision(c, verdict, reason, self.gates.get(i, ()), self.score.get(i), turns, None if winner is None else self.all[winner].label)

    def order(self, i):
        """From the best to the worst, and the same whatever order they came in"""
        c = self.all[i]
        return -round(self.score.get(i, 0.0), 9), _RANK.get(c.plan_kind, len(_RANK)), c.plan_kind, _text(c.params), c.ir_fingerprint, c.proof_id, c.module, i

    def open(self, want=lambda c: True):
        return [i for i, c in enumerate(self.all) if i not in self.said and want(c)]

    def duplicates(self):
        """The same function in two codegen units is one entry. For hints the unit counts: the plan names it."""
        first = {}
        for i in sorted(self.open(), key=self.order):
            c = self.all[i]
            key = c.section, c.plan_kind, c.slot, c.ir_fingerprint, _text(c.params), None if c.replaces else c.module
            if key in first:
                self.say(i, DUPLICATE, "the same entry as another one", first[key])
            else:
                first[key] = i

    def margins(self):
        for i in self.open(lambda c: c.replaces):
            if bad := [g for g in self.gates[i] if not g.passed]:
                self.say(i, REJECTED, "; ".join(f"{g.name}: {g.says}" for g in bad))
        # Where there is a `seq_scan` for a loop, any other byte ends that loop, so the size of the set says how long a run can be, whoever skips it. `seq_subset_scan` takes smaller
        # sets because its loops go on behind such a byte. In this loop it would be the same kernel under another name.
        few = {self.all[i].slot for i in self.gates if self.all[i].plan_kind == "seq_scan" and narrow(self.all[i])}
        for i in self.open(lambda c: c.plan_kind == "seq_subset_scan" and c.slot in few):
            if why := narrow(self.all[i]):
                self.say(i, REJECTED, f"short_runs: {why}, since any other byte ends this loop")

    def units(self, slot):
        """What competes for one loop: single kernels, and runs of a parser that read the same byte. The best of a unit comes first."""
        out = {}
        for i in sorted(slot, key=self.order):
            c = self.all[i]
            key = ("run", c.ir_fingerprint, json.dumps(c.params.get("loads"))) if c.plan_kind == "seq_parser_run" else ("one", i)
            out.setdefault(key, []).append(i)
        return list(out.values())

    def variants(self, unit):
        """At most four runs, and one for each way through the loop."""
        kept, ways = [], {}
        for i in unit:
            way = json.dumps(self.all[i].params.get("ways"))
            if way in ways:
                self.say(i, LOST, "another run for the same way through the loop skips it better", ways[way])
            elif len(kept) == plan_schema.PARSER_VARIANTS:
                self.say(i, LOST, f"more than {plan_schema.PARSER_VARIANTS} runs for one byte", kept[0])
            else:
                kept.append(i)
                ways[way] = i
        return kept

    def loop(self, slot):
        """The kernels that win one loop, or []"""
        units = self.units(slot)
        kinds = lambda us: {self.all[u[0]].plan_kind for u in us}  # noqa: E731
        if "seq_crc_fold" in kinds(units):
            best = [u for u in units if self.all[u[0]].plan_kind == "seq_crc_fold"]
        else:
            beaten = set().union(*(SPECIAL.get(k, ()) for k in kinds(units)))
            best = [u for u in units if self.all[u[0]].plan_kind not in beaten]
        won = min(best, key=lambda u: self.order(u[0]))
        top = won[0]
        for u in units:
            if u is not won:
                for i in u:
                    higher = self.score[i] > self.score[top] + 1e-9
                    why = f"{self.all[top].plan_kind} is made for this loop" if higher else f"score {self.score[i]:.2f} against {self.score[top]:.2f}"
                    self.say(i, LOST, why, top)
        return self.variants(won)

    def loops(self):
        """Loops from the outside in."""
        replaced = {}  # (function, hook, header) -> the winner
        slots, weak = {}, []
        for i in self.open(lambda c: c.section == "stage2_lowering"):
            slots.setdefault(self.all[i].slot, []).append(i)
        versions = {}
        for i in self.open(lambda c: c.plan_kind == "version"):
            versions.setdefault(self.all[i].slot, []).append(i)
        for slot in sorted(slots, key=lambda s: (min(len(self.all[i].loop.parents) for i in slots[s]), s)):
            mine = slots[slot]
            around = next((replaced[slot[:2] + (p,)] for i in mine for p in self.all[i].loop.parents if slot[:2] + (p,) in replaced), None)
            if around is not None:
                for i in mine:
                    self.say(i, OUTER, "the loop around it is replaced", around)
                continue
            won = self.loop(mine)
            rivals = versions.get(slot, [])
            if rivals and self.score[won[0]] < VERSION_BAR:
                weak.append((slot, won, min(rivals, key=self.order)))
                continue
            for i in won:
                self.say(i, ACCEPTED, "the best for this loop")
            replaced[slot] = won[0]
        # Next to another kernel there is no second version of a loop, see `hints`. Then a weak kernel is better than nothing, but not if it
        # would take the place of a loop that has a kernel, or of one inside it.
        for slot, won, rival in weak:
            near = [(s[2], i) for s, i in replaced.items() if s[:2] == slot[:2]]
            free = all(slot[2] not in self.all[i].loop.parents for _, i in near) and not {h for h, _ in near} & set(self.all[won[0]].loop.parents)
            for i in won:
                if near and free:
                    self.say(i, ACCEPTED, "the best for this loop, a second version of it would not go with the other kernels of the function")
                else:
                    self.say(i, LOST, f"score {self.score[i]:.2f}: below {VERSION_BAR} a second version of the loop is preferred", rival)
            if near and free:
                replaced[slot] = won[0]
        return replaced

    def crowds(self, replaced):
        """The scans that find no place in their function any more, as [(index, reason)]. Who saves the most comes first; if nobody knows for one of them how often it runs, the
        best score does. One that is too large does not stand in the way of a smaller one behind it. Only what stays in the function counts, the search itself is a helper."""
        functions, out = {}, []
        for slot, i in replaced.items():
            if self.all[i].plan_kind == "seq_scan":
                functions.setdefault(slot[:2], []).append(i)
        for _, mine in sorted(functions.items()):
            sizes = {i: inline_bytes(self.all[i].cost) for i in mine}
            if len(mine) < 2 or sum(sizes.values()) <= SCANS_MAX:  # one alone is no crowd, and `code_size` has seen it
                continue
            gains = {i: kernel_gain(self.all[i]) for i in mine}
            known, taken = None not in gains.values(), 0
            for i in sorted(mine, key=lambda i: (-round(gains[i], 6) if known else 0, self.order(i)[:-1], self.all[i].header_block, i)):
                if taken + sizes[i] <= SCANS_MAX:
                    taken += sizes[i]
                else:
                    out.append((i, f"function_size: {len(mine)} scans of this function would leave {sum(sizes.values())} bytes in line, {SCANS_MAX} at most, and those that save more come first"))
        return out

    def settled(self):
        """`loops`, until everything has a place. When a scan has to go, its loop is free again for whoever had lost to it, so it is all decided anew without that one."""
        while True:
            before = dict(self.said)
            replaced = self.loops()
            crowd = self.crowds(replaced)
            if not crowd:
                return replaced
            self.said = before
            for i, why in crowd:
                self.say(i, REJECTED, why)

    def tables(self):
        """Formulas for loops that nobody can name. One kernel for each."""
        first = {}
        for i in sorted(self.open(lambda c: c.section == "pixel_kernels"), key=self.order):
            formula = self.all[i].params.get("formula")
            if formula in first:
                self.say(i, LOST, "another kernel for the same formula", first[formula])
            else:
                first[formula] = i
                self.say(i, ACCEPTED, "the plugin finds the loop by its formula")

    def bundles(self, replaced):
        """Kernels or hints, for every function that has both. If the hints win, they win all of it: a single one changes the fingerprint that all its kernels were
        proved for. So a function with many hints does not lose them to one kernel that hardly pays (yazi: `decompress`)."""
        kernels, hints = {}, {}
        for i, d in self.said.items():
            if d.verdict == ACCEPTED and d.candidate.section == "stage2_lowering":
                kernels.setdefault(d.candidate.slot[:2], []).append(i)
        for i in self.open(lambda c: c.section == "stage1_hints"):
            c = self.all[i]
            hints.setdefault(c.slot[:2], {}).setdefault(c.module, []).append(i)
        for where in sorted(kernels.keys() & hints.keys()):
            mine, some = [self.all[i] for i in kernels[where]], [[self.all[i] for i in m] for _, m in sorted(hints[where].items())]
            keep, why = keeps_kernels(mine, max(some, key=lambda m: sum(map(hint_gain, m))))  # the same function in two modules is one function
            if keep:
                continue
            first = min((i for m in hints[where].values() for i in m), key=self.order)
            # Also those that one of these kernels has beaten, or lay around. What had to make room for a second version of its loop has its reason already.
            for i, d in list(self.said.items()):
                if d.candidate.section == "stage2_lowering" and d.candidate.slot[:2] == where and d.verdict in (ACCEPTED, LOST, OUTER) and not (d.winner or "").startswith("evis_hints:"):
                    self.say(i, LOST, f"the hints of this function are worth more: {why}", first)
            for slot in [s for s in replaced if s[:2] == where]:
                del replaced[slot]

    def hints(self, replaced):
        """What changes the code around the kernels: hints, guards of C loops, and the stop for SLP. Hints run in front of the kernels, and after one
        the function has another fingerprint, so the plugin would refuse every kernel in it. SLP comes behind them and changes nothing there."""
        self.bundles(replaced)
        functions = {}
        for (function, hook, _), i in replaced.items():
            functions.setdefault((function, hook), i)
        for i in self.open(lambda c: c.section != "stage0_clang_guards"):
            c = self.all[i]
            if c.section == "stage1_hints" and c.slot[:2] in functions:
                self.say(i, INSIDE, "a kernel replaces a loop in this function", functions[c.slot[:2]])
                continue
            loops = (*(c.loop.parents if c.loop else ()), c.header_block)
            hit = next((replaced[c.slot[:2] + (h,)] for h in loops if c.slot[:2] + (h,) in replaced), None)
            if hit is not None:
                self.say(i, INSIDE, "the loop is replaced", hit)
        # A second version of a loop needs its test ("guard"), which it brings along. Other hints name each other.
        while True:
            left = {(self.all[i].module, self.all[i].function, self.all[i].params.get("id")) for i in self.open(lambda c: c.section == "stage1_hints")}
            lost = [(i, r) for i in self.open(lambda c: c.section == "stage1_hints") for r in self.all[i].params.get("requires", ())
                    if r != "guard" and (self.all[i].module, self.all[i].function, r) not in left]
            if not lost:
                break
            for i, r in lost:
                self.say(i, REQUIRES, f"it relies on {r}, which is not in the plan")
        for i in self.open():
            self.say(i, ACCEPTED, "nothing else changes this loop")


@dataclass
class PlannerLog:
    refusals: list = field(default_factory=list)
    # Ordinary and strided evidence omits the module. Keep it out of the proof digest.
    modules: dict = field(default_factory=dict)


# driver.candidates and driver.wanted copy plain lists, including empty ones. Hand the
# completed log to arbitration separately, scoped to this execution context.
pending_log = contextvars.ContextVar("planner_log", default=None)


@dataclass(frozen=True)
class _Result(ArbiterResult):
    # A refusal need not have a candidate. It cannot compete, acquire a proof or change counts.
    planner_refusals: tuple = field(default=(), compare=False)


def _gate_refusals(decisions, modules):
    """Describe refusals of proved vector loops using the gates already evaluated by this round."""
    for d in decisions:
        c = d.candidate
        if d.verdict != REJECTED or c.plan_kind not in ("vec_lanes", "vec_copy", "seq_bitbuf_refill", "seq_bitclosed"):
            continue
        if c.plan_kind == "seq_bitbuf_refill":
            family = "bitbuf"
        elif c.plan_kind == "seq_bitclosed":
            family = "bitclosed"
        else:
            family = next((name for key, name in (("reductions", "reduction"), ("walker", "walker"), ("fission", "fission"), ("cold", "coldexit"), ("dynout", "dynout"))
                           if key in c.params), "strided" if "instructions" in c.evidence else "ordinary")
        module = c.module or modules.get((c.slot, c.ir_fingerprint, c.params.get("turn_sha256")), "")
        bad = [g for g in d.gates if not g.passed]
        for llvm in (False, True):
            reasons = [f"{g.name}: {g.says}" for g in bad if (g.name == "llvm_vectorized") == llvm]
            if reasons:
                yield dict(family=family, hook=c.plan_hook, module=module, function=c.function, header=c.header_block,
                           source=c.evidence.get("source", ""), width=c.params.get("lanes", c.params.get("width")),
                           stage="llvm_vectorized" if llvm else "price_rejected", reason="; ".join(reasons), origin="arbiter")


def arbitrate(candidates):
    """An ArbiterResult with one decision per candidate and a separate snapshot of refusal diagnostics."""
    r = _Round(candidates)
    log = pending_log.get() or PlannerLog()
    pending_log.set(None)
    r.duplicates()
    r.margins()
    replaced = r.settled()
    r.tables()
    r.hints(replaced)
    decisions = tuple(r.said[i] for i in range(len(r.all)))
    return _Result(decisions, (*log.refusals, *_gate_refusals(decisions, log.modules)))


# -- the plan -----------------------------------------------------------------------------------------------------------------

def _proof(c):
    return c.proof_id if c.section == "stage3_anti_slp" or ":" in c.proof_id else f"bitwuzla+z3:{c.proof_id}"


def _params(d):
    """The parameters of a kernel, with the number of turns that the arbiter asks for. vec_lanes and vec_copy have no `min` of their own:
    the plugin enters them from one block on. They get one only if that is not enough."""
    c = d.candidate
    return {**c.params, "min": max(d.min_turns, c.params.get("min", 0))} if "min" in c.params or d.min_turns > c.cost.min_turns else dict(c.params)


def make_plan(result, vec_source, seq_kernels):
    """(the sealed plan, the decisions with the ids of their entries). The order of entries follows from what they say."""
    sections, ids = {s: [] for s in plan_schema.SECTIONS}, {}
    won = [(i, d) for i, d in enumerate(result.decisions) if d.verdict == ACCEPTED]
    of = lambda section: sorted(((i, d) for i, d in won if d.candidate.section == section),  # noqa: E731
                                key=lambda x: (x[1].candidate.module if section == "stage1_hints" else "", *x[1].candidate.slot, _text(x[1].candidate.params), x[1].candidate.proof_id))

    for i, d in of("stage0_clang_guards"):
        c, p = d.candidate, d.candidate.params
        ids[i] = p["id"]
        sections["stage0_clang_guards"].append({"id": p["id"], "module_sha256": c.ir_fingerprint, "function": c.function, "header": c.header_block, "draft_sha256": p["draft_sha256"],
                                                "noalias": p["noalias"], "proof": _proof(c)})
    functions = {}
    for i, d in of("stage1_hints"):
        c = d.candidate
        functions.setdefault((c.module, c.function, c.plan_hook, c.ir_fingerprint, c.params["blocks"]), []).append((i, c))
    for n, ((module, function, hook, ir, blocks), hs) in enumerate(functions.items(), 1):
        name = f"hint_{n:04}"
        ids.update((i, name) for i, _ in hs)
        proofs = sorted({c.proof_id for _, c in hs})  # one proof for the entry: the only one, or the digest over all
        proof = proofs[0] if len(proofs) == 1 else plan_schema.sha256_hex("".join(p + "\n" for p in proofs))
        sections["stage1_hints"].append({"id": name, "module": module, "function": function, "hook": hook, "ir_sha256": ir, "blocks": blocks,
                                         "hints": sorted(({k: v for k, v in c.params.items() if k != "blocks"} for _, c in hs), key=lambda h: h["id"]), "proof": f"bitwuzla+z3:{proof}"})
    for i, d in of("pixel_kernels"):
        p = _params(d)
        ids[i] = f"pixel_kernels[{len(sections['pixel_kernels'])}]"
        sections["pixel_kernels"].append({"formula": p["formula"], "asm": p["asm"], "min": p["min"], "proof": _proof(d.candidate)})
    for i, d in of("stage2_lowering"):
        c = d.candidate
        ids[i] = f"low_{len(sections['stage2_lowering']) + 1:04}"
        sections["stage2_lowering"].append({"id": ids[i], "engine": c.plan_engine, "kind": c.plan_kind, "function": c.function, "region": c.region_id, "hook": c.plan_hook,
                                            "ir_sha256": c.ir_fingerprint, "header": c.header_block, "priority": round(100 * d.score), "params": _params(d), "proof": _proof(c)})
    for i, d in of("stage3_anti_slp"):
        c = d.candidate
        ids[i] = f"slp_{len(sections['stage3_anti_slp']) + 1:04}"
        sections["stage3_anti_slp"].append({"id": ids[i], "function": c.function, "hook": c.plan_hook, "ir_sha256": c.ir_fingerprint, "header": c.header_block,
                                            "widths": c.params["widths"], "mode": c.params["mode"], "proof": _proof(c)})
    named = [ArbiterDecision(**{**{k: getattr(d, k) for k in d.__dataclass_fields__}, "entry_id": ids.get(i)}) for i, d in enumerate(result.decisions)]
    return plan_schema.build_plan(sections, vec_source, seq_kernels), named


def write(path, result, vec_source, seq_kernels, key=None):
    """evis_plan.json, and next to it evis_plan.proofs.json with the evidence and every decision. Returns the plan.

    The companion is written first: a plan never lies there without its proofs."""
    plan, decisions = make_plan(result, vec_source, seq_kernels)
    side = {"schema": "evis.proofs.v1", "plan_sha256": plan["digests"]["plan_sha256"], "plan_hmac": plan_schema.plan_hmac(plan, key) if key else None,
            "planner_refusals": getattr(result, "planner_refusals", ()),
            "counts": result.count(), "evidence": {d.candidate.proof_id: d.candidate.evidence for d in decisions}, "arbiter_decisions": [d.as_dict() for d in decisions]}
    plan_schema.write_text(companion(path), json.dumps(side, indent=1, sort_keys=True) + "\n")
    plan_schema.write_plan(path, plan)
    return plan


def companion(path):
    from pathlib import Path
    return Path(path).with_suffix(".proofs.json")

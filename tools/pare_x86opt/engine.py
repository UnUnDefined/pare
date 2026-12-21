"""The target-independent machine-code optimizer.

Input: the assembly llc printed for one codegen unit, and the object that the
same assembly assembles to. Output: edited assembly, or nothing.

A rewrite is applied only if all of these hold, in this order:

1. every instruction it introduces is allowed by the function's target features,
   and its bytes are the ones the compiler's own assembler produces for it;
2. it reads no location that the original window did not read (so no proof made
   elsewhere in the function, on the original liveness, is disturbed);
3. two SMT solvers both refute a difference on every live-out location;
4. the microarchitectural model predicts no loss;
5. the ISA's formal specification certifies each of its obligations (cached by the
   exact bytes). An obligation is a small, unconditional equivalence: the window
   itself, or, for a forwarded copy, one theorem per use (`copy; use(dst)` equals
   `copy; use(src)`) and one that the copy is then dead. The engine's own part is
   the frame between them: no instruction in between writes the copy's source or
   destination, which is also what the solvers have just proved of the whole window;
6. after reassembly, every other section of the object is byte-identical, and the
   touched functions decode to exactly the instructions that were proved.

A rewritten function is padded back to its original size after its last instruction,
with bytes that are never executed, so no other function moves: code that the optimizer
did not touch keeps its address, its alignment and its position in the cache.

Any doubt at any step leaves the unit untouched.
"""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import time

from .asmfile import ALIGN, Assembly
from .elfobj import Obj
from .isa import Candidate, Certificate, FormalISA, Unprovable

CONTEXT = 6          # instructions of preceding context offered to the solvers
MOVES = ("dead", "redundant", "forward", "fuse")
PROBE = ".text.pare_x86opt_probe"
FILL = 0xCC          # int3: what follows a function's last instruction is never reached
LONE_PREFIXES = {"data16", "rex64", "lock", "rep", "repe", "repz", "repne", "repnz", "notrack"}


class Skip(Exception):
    """A function or unit the optimizer declines, with the reason."""


@dataclass
class Bound:
    """An instruction line with the bytes it assembled to."""

    line: int
    insn: object
    info: object
    offset: int
    reloc: bool          # the linker fills part of it
    pinned: bool         # unwind directives describe it, or it was written with bare prefixes
    adjacent: bool       # the next instruction follows with no label or directive between
    target: str = ""     # label of a direct branch


@dataclass
class View:
    fn: object
    bound: list
    labels: dict          # label -> index of the instruction it precedes
    size: int = 0         # bytes of the function as assembled
    live_after: list = field(default_factory=list)
    blocks: list = field(default_factory=list)     # (start, stop)


def _mnemonic_ok(written, decoded):
    """A loose check that a line and its bytes are the same instruction. The strict one
    is `validate`, on the final object."""
    a, b = written.lower(), decoded.split()[0].lower() if decoded.split() else ""
    for family in ("cmov", "set", "j"):
        if a.startswith(family) and b.startswith(family):
            return True
    alias = {"sal": "shl", "movabs": "mov", "cltq": "cdq", "cqto": "cqo", "cwtl": "cwd", "cltd": "cdq"}
    a, b = alias.get(a[:6], alias.get(a[:3], a))[:3], alias.get(b[:6], alias.get(b[:3], b))[:3]
    return a == b or a[:2] == b[:2]


def bind(fn, obj: Obj, isa: FormalISA) -> View:
    if fn.data:
        raise Skip("data_in_body")
    try:
        section, value, size = obj.function(fn.name)
    except KeyError:
        raise Skip("no_symbol") from None
    if not section.executable or value != 0 or size != len(section.data):
        raise Skip("shared_section")
    try:
        insns = isa.decode(section.data[value:value + size], ip=value)
    except ValueError:
        raise Skip("undecodable") from None
    offsets, at = [], value
    for insn in insns:
        offsets.append(at)
        at += len(insn.raw)
    relocs = sorted(r[0] for r in section.relocs)
    bound, labels = [], {}
    pos = align = 0
    prefixed = padded = False
    items = fn.items
    for n, item in enumerate(items):
        if item.kind == "directive":
            if item.name == ".org":
                padded = True       # ours: fill up to the function's original size
            if item.name in ALIGN:
                try:
                    amount = int(item.operands.split(",")[0], 0)
                except ValueError:
                    raise Skip("alignment") from None
                align = 1 << amount if item.name == ".p2align" else amount
            continue
        if item.kind == "label":
            labels[item.name] = len(bound)
            continue
        if item.name in LONE_PREFIXES and not item.operands:
            prefixed = True      # a prefix on a line of its own belongs to the next instruction
            continue
        if align:
            # Filler runs up to the boundary. A written `nop` that follows starts on it.
            while pos < len(insns) and offsets[pos] % align and isa.info(insns[pos]).padding:
                pos += 1
            align = 0
        if pos >= len(insns):
            raise Skip("more_lines_than_instructions")
        insn = insns[pos]
        info = isa.info(insn)
        if not prefixed and not _mnemonic_ok(item.name, info.text):
            raise Skip(f"line_mismatch:{item.name}/{info.text.split()[0]}")
        offset = offsets[pos]
        following = items[n + 1] if n + 1 < len(items) else None
        bound.append(Bound(
            line=item.no, insn=insn, info=info, offset=offset,
            reloc=any(offset <= r < offset + info.size for r in relocs),
            pinned=prefixed or (following is not None and following.kind == "directive"
                                and following.name.startswith(".cfi_")
                                and following.name != ".cfi_endproc"),
            adjacent=following is not None and following.kind == "insn",
            target=item.operands.strip() if info.branch else "",
        ))
        prefixed = False
        pos += 1
    while padded and pos < len(insns) and insns[pos].raw == bytes([FILL]):
        pos += 1
    if pos != len(insns) or not bound:
        raise Skip("more_instructions_than_lines")
    return View(fn, bound, labels, size=size)


def analyse(view: View, isa: FormalISA):
    """Basic blocks and the locations live after each instruction."""
    bound = view.bound
    n = len(bound)
    leaders = {0} | {i for i in view.labels.values() if i < n}
    for i, b in enumerate(bound):
        if (b.info.branch or b.info.barrier) and i + 1 < n:
            leaders.add(i + 1)
    starts = sorted(leaders)
    blocks = [(s, e) for s, e in zip(starts, starts[1:] + [n])]
    block_of = {s: k for k, (s, _) in enumerate(blocks)}
    universe = set(isa.exit_live())
    for b in bound:
        universe |= b.info.uses | b.info.defs
    everything = frozenset(universe)
    # What the ABI leaves live at a call or return. Anything opaque keeps everything.
    outside = frozenset(isa.exit_live() | (universe - isa.tracked()))
    successors, leaves = [], []
    for k, (s, e) in enumerate(blocks):
        last = bound[e - 1]
        succ, leave = [], False
        falls = last.info.conditional or not (last.info.branch or last.info.barrier)
        if last.info.branch:
            target = view.labels.get(last.target)
            if target is not None and target < n:
                succ.append(block_of[target])
            else:
                leave = True        # a jump out of the function
        if falls:
            if k + 1 < len(blocks):
                succ.append(k + 1)
            else:
                leave = True
        successors.append(succ)
        leaves.append(leave)
    live_in = [frozenset()] * len(blocks)
    live_after = [frozenset()] * n
    changed = True
    while changed:
        changed = False
        for k in range(len(blocks) - 1, -1, -1):
            s, e = blocks[k]
            # A jump out may go to this function's own cold part, not across the ABI.
            live = set(everything) if leaves[k] else set()
            for t in successors[k]:
                live |= live_in[t]
            for i in range(e - 1, s - 1, -1):
                info = bound[i].info
                live_after[i] = frozenset(live)
                if info.barrier:
                    live = set(outside if info.boundary else everything)
                else:
                    live = set(info.uses) | (live - info.kills)
            if frozenset(live) != live_in[k]:
                live_in[k] = frozenset(live)
                changed = True
    view.blocks, view.live_after = blocks, live_after


def exposed(infos):
    """Locations a sequence reads before it has certainly overwritten them."""
    reads, killed = set(), set()
    for info in infos:
        reads |= info.uses - killed
        killed |= info.kills
    return reads


@dataclass
class Proposal:
    view: View
    candidate: Candidate
    indices: list               # the instructions the proof is about, in order
    live_out: frozenset
    block: tuple
    obligations: list = None    # (before, after, live) kernels for the formal model
    keys: list = None
    proofs: list = None
    cost: dict = None
    certs: list = None

    @property
    def before(self):
        return [self.view.bound[i] for i in self.indices]

    @property
    def gain(self):
        changes = self.candidate.edits
        saved = sum(self.view.bound[i].info.size - (len(new.raw) if new is not None else 0)
                    for i, new in changes.items())
        cycles = (self.cost["before"] - self.cost["after"]) if self.cost else 0.0
        return (round(cycles, 4), saved)


def free(b: Bound):
    """An instruction a rewrite may remove or change."""
    return b.info.pure and not b.reloc and not b.pinned


def context(view, isa, i, start):
    """Up to CONTEXT instructions that certainly ran just before `i`, oldest first: the rest
    of its block, and on through a block that can only be entered by falling out of the one
    above it past a conditional branch that changes nothing."""
    bound, entries = view.bound, set(view.labels.values())
    out, j = [], i
    while len(out) < CONTEXT and j > 0:
        j -= 1
        b = bound[j]
        if j < start:
            # Crossing into the block above.
            if j + 1 in entries:
                break
            if b.info.branch and b.info.conditional and not b.info.defs and not b.info.barrier:
                continue
            if b.info.branch or b.info.barrier:
                break
        if not b.info.modelled or b.reloc:
            break
        out.append(j)
    return out[::-1]


def propose(view: View, isa: FormalISA, moves):
    bound, live_after = view.bound, view.live_after
    for s, e in view.blocks:
        for i in range(s, e):
            b = bound[i]
            if not free(b):
                continue
            live = live_after[i]
            if not b.info.defs & live:
                if "dead" in moves:
                    yield Proposal(view, Candidate("dead", i, i + 1, [], {i: None}), [i], live, (s, e))
                continue
            if "redundant" in moves:
                before = context(view, isa, i, s)
                # Worth asking the solvers: the same instruction ran just before, a copy
                # between the same two registers did, or the backend says its kind is
                # often a no-op in context.
                copy = isa.copy_of(b.insn)
                repeats = any(bound[j].insn.raw == b.insn.raw for j in before) or (
                    copy and any(isa.copy_of(bound[j].insn) in (copy, copy[::-1]) for j in before))
                # A hinted kind can only be a no-op because of something the context computed.
                fed = isa.redundancy_hint(b.insn) and any(bound[j].info.defs & b.info.uses for j in before)
                if before and (repeats or fed):
                    yield Proposal(view, Candidate("redundant", before[0], i + 1,
                                                   [bound[j].insn for j in before], {i: None}),
                                   before + [i], live, (s, e))
            copy = isa.copy_of(b.insn) if "forward" in moves else None
            if copy:
                proposal = forward(view, isa, i, e, *copy)
                if proposal:
                    proposal.block = (s, e)
                    yield proposal
            if "fuse" in moves and i + 1 < e and b.adjacent and free(bound[i + 1]):
                for fused in isa.fuse(b.insn, bound[i + 1].insn):
                    yield Proposal(view, Candidate("fuse", i, i + 2, [fused], {i: fused, i + 1: None}),
                                   [i, i + 1], live_after[i + 1], (s, e))


def forward(view, isa, i, end, dst, src):
    """Read the copy's source at every later use of its destination, and drop the copy."""
    bound, live_after = view.bound, view.live_after
    after, edits, last = [], {i: None}, None
    for k in range(i + 1, end):
        b = bound[k]
        if not b.info.modelled or b.reloc:
            break
        if dst in b.info.uses:
            new = isa.substitute(b.insn, dst, src)
            if new is None or b.pinned:
                break
            after.append(new)
            edits[k] = new
            last = k
        else:
            after.append(b.insn)
        if dst not in live_after[k]:
            break
        if src in b.info.defs:
            break
    if last is None or dst in live_after[last]:
        return None
    after = after[:last - i]
    edits = {k: v for k, v in edits.items() if k <= last}
    return Proposal(view, Candidate("forward", i, last + 1, after, edits),
                    list(range(i, last + 1)), live_after[last], (0, 0))


def kernels(isa, p: Proposal):
    """The unconditional equivalences that together justify a proposal."""
    c, bound = p.candidate, p.view.bound
    if c.kind != "forward":
        return [([b.insn for b in p.before], c.after, p.live_out)]
    i = c.start
    copy = bound[i].insn
    dst, src = isa.copy_of(copy)
    # One theorem per use, on every state the copy can leave behind, keeping both registers
    # for the uses still to come. Then the copy itself, which nothing reads any more.
    out = [([copy, bound[k].insn], [copy, new], p.view.live_after[k] | {dst, src})
           for k, new in sorted(c.edits.items()) if new is not None]
    out.append(([copy], [], isa.tracked() - {dst}))
    return out


class Optimizer:
    def __init__(self, isa: FormalISA, store, *, certificates="antt", use_cost=True,
                 moves=MOVES, workdir=None, rounds=2):
        if certificates not in ("antt", "audit", "smt"):
            raise ValueError("certificates must be antt, audit or smt")
        self.isa, self.store = isa, store
        # antt: apply only what the formal model certifies. audit: ask it, apply anyway.
        # smt: do not ask. The last two exist to measure what the first leaves behind.
        self.certificates, self.use_cost = certificates, use_cost
        self.moves, self.workdir, self.rounds = tuple(moves), workdir, rounds
        self.stats = Counter()
        self.times = Counter()
        self.skips = Counter()
        self.rewrites = []
        self.memo = {}      # solver verdicts by exact bytes and live set, across rounds

    # --- one unit --------------------------------------------------------------
    def run(self, asm_text, obj_bytes, assemble, features_for):
        """Returns (new assembly, new object) or None when nothing was changed."""
        best = None
        for _ in range(self.rounds):
            result = self.once(asm_text, obj_bytes, assemble, features_for)
            if result is None:
                break
            asm_text, obj_bytes = best = result
            self.stats["rounds"] += 1
        return best

    def once(self, asm_text, obj_bytes, assemble, features_for):
        isa = self.isa
        start = time.perf_counter()
        asm, obj = Assembly(asm_text), Obj(obj_bytes)
        views = []
        first = self.stats["rounds"] == 0
        for fn in asm.functions:
            try:
                view = bind(fn, obj, isa)
            except Skip as skip:
                if first:
                    self.stats["functions"] += 1
                    self.skips[str(skip)] += 1
                continue
            analyse(view, isa)
            views.append(view)
            if first:       # count the unit once, as the compiler emitted it
                self.stats["functions"] += 1
                self.stats["functions_analysed"] += 1
                self.stats["blocks"] += len(view.blocks)
                self.stats["instructions"] += len(view.bound)
                self.stats["loops"] += sum(
                    1 for s, e in view.blocks if view.bound[e - 1].info.branch
                    and view.labels.get(view.bound[e - 1].target, e) <= s)
        proposals = [p for view in views for p in propose(view, isa, self.moves)]
        self.times["analyse"] += time.perf_counter() - start

        start = time.perf_counter()
        proposals = self.canonical(proposals, assemble)
        self.times["encode"] += time.perf_counter() - start

        start = time.perf_counter()
        proved = []
        for p in proposals:
            self.stats["candidates"] += 1
            self.stats["candidates_" + p.candidate.kind] += 1
            if self.admit(p, features_for(p.view.fn.name)):
                proved.append(p)
        self.times["prove"] += time.perf_counter() - start

        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=8) as pool:      # the model is a subprocess
            costed = [p for p, ok in zip(proved, pool.map(self.worth, proved)) if ok]
        self.times["cost"] += time.perf_counter() - start

        start = time.perf_counter()
        certified = self.certify(costed)
        self.times["certify"] += time.perf_counter() - start

        chosen = self.select(certified)
        if not chosen:
            return None
        expected = {}
        for p in chosen:
            view = p.view
            plan = expected.setdefault(view.fn.name, {"view": view, "edits": {}})
            for i, new in p.candidate.edits.items():
                if new is None:
                    asm.remove(view.bound[i].line)
                else:
                    asm.replace(view.bound[i].line, isa.render(new))
                plan["edits"][i] = new
        for plan in expected.values():
            self.keep_size(asm, plan["view"])
        start = time.perf_counter()
        text = asm.text()
        try:
            new_obj = assemble(text)
            self.validate(obj, Obj(new_obj), Assembly(text), expected)
        except (Skip, ValueError, OSError) as failure:
            self.stats["units_failed_validation"] += 1
            self.skips["validation:" + str(failure)[:80]] += 1
            return None
        finally:
            self.times["assemble_validate"] += time.perf_counter() - start
        for p in chosen:
            self.stats["applied"] += 1
            self.stats["applied_" + p.candidate.kind] += 1
            self.stats["bytes_saved"] += p.gain[1]
            self.stats["instructions_removed"] += sum(new is None for new in p.candidate.edits.values())
            self.rewrites.append(self.describe(p))
        return text, new_obj

    def keep_size(self, asm, view):
        """Fill a shrunken function back to its size, past its last instruction, so that
        nothing after it in the link moves. Each function has its section to itself, so the
        offset is the size."""
        fn = view.fn
        if any(item.kind == "directive" and item.name == ".org" for item in fn.items):
            return                  # an earlier round already pinned the size
        closing = [item for item in fn.items if item.kind == "label" and item.no > view.bound[-1].line]
        at = closing[0].no if closing else fn.end
        asm.lines[at] = "\t.org\t%d, %#x\n" % (view.size, FILL) + asm.lines[at]
        self.stats["functions_padded"] += 1

    def canonical(self, proposals, assemble):
        """Take each new instruction's bytes from the compiler's own assembler, so that what
        is proved is what will be emitted. A proposal whose text assembles to anything else
        than the instruction intended is dropped."""
        isa = self.isa
        fresh = [(p, i) for p in proposals for i, new in p.candidate.edits.items() if new is not None]
        if not fresh:
            return proposals
        lines = [f'\t.section\t{PROBE},"ax",@progbits']
        lines += [isa.render(p.candidate.edits[i]) for p, i in fresh]
        try:
            section, = [s for s in Obj(assemble("\n".join(lines) + "\n")).sections if s.name == PROBE]
            encoded = isa.decode(section.data)
        except (ValueError, OSError):
            self.stats["encode_failed"] += 1
            return [p for p in proposals if all(new is None for new in p.candidate.edits.values())]
        if len(encoded) != len(fresh):
            self.stats["encode_failed"] += 1
            return [p for p in proposals if all(new is None for new in p.candidate.edits.values())]
        # Whatever the assembler made of the text is what gets proved, so a rendering that
        # went astray can only fail its proof.
        for (p, i), real in zip(fresh, encoded):
            c = p.candidate
            intended = c.edits[i]
            self.stats["encode_differs"] += intended.raw != real.raw
            c.after = [real if a is intended else a for a in c.after]
            c.edits[i] = real
        return proposals

    # --- the verdicts ------------------------------------------------------------
    def admit(self, p: Proposal, allowed):
        c, isa = p.candidate, self.isa
        # Features are judged on the bytes that will be emitted, not on what was intended.
        needs = [isa.required_features(new) for new in c.edits.values() if new is not None]
        if any(n is None or not n <= allowed for n in needs):
            self.stats["rejected_feature"] += 1
            return False
        after_info = [isa.info(a) for a in c.after]
        if not exposed(after_info) <= exposed([b.info for b in p.before]):
            self.stats["rejected_new_read"] += 1
            return False
        if not all(i.modelled for i in after_info) or not all(b.info.modelled for b in p.before):
            self.stats["rejected_unmodelled"] += 1
            return False
        try:
            whole = self.prove([b.insn for b in p.before], c.after, p.live_out)
            # Drop leading context that the proof does not need, so that the certificate is
            # about the smallest window and is shared by every site with that window.
            while c.kind == "redundant" and len(p.indices) > 1:
                try:
                    smaller = self.prove([b.insn for b in p.before[1:]], c.after[1:], p.live_out)
                except Unprovable:
                    break
                whole, p.indices, c.after = smaller, p.indices[1:], c.after[1:]
                c.start = p.indices[0]
            p.obligations = kernels(isa, p)
            p.proofs = [whole] if c.kind != "forward" else [self.prove(*o) for o in p.obligations]
        except Unprovable:
            self.stats["smt_refuted"] += 1
            self.stats["smt_refuted_" + c.kind] += 1
            return False
        self.stats["smt_proved"] += 1
        self.stats["smt_proved_" + c.kind] += 1
        self.stats["obligations"] += len(p.obligations)
        p.keys = [isa.cert_key(*obligation) for obligation in p.obligations]
        return True

    def prove(self, before, after, live_out):
        """Both solvers, once per distinct question."""
        key = (tuple(i.raw for i in before), tuple(i.raw for i in after),
               frozenset(live_out & self.isa.tracked()))
        if key not in self.memo:
            try:
                self.memo[key] = self.isa.prove(before, after, live_out)
            except Unprovable as refusal:
                self.memo[key] = refusal
        else:
            self.stats["smt_memo_hits"] += 1
        if isinstance(self.memo[key], Unprovable):
            raise self.memo[key]
        return self.memo[key]

    def worth(self, p: Proposal):
        if not self.use_cost:
            return True
        view, (s, e) = p.view, p.block
        edits = p.candidate.edits
        # The enclosing block as a loop body, without calls and returns, which the model
        # cannot price. Each replacement sits exactly where the original was.
        body = [(i, b) for i, b in enumerate(view.bound[s:e], s) if not b.info.barrier]
        before = b"".join(b.insn.raw for _, b in body)
        after = b"".join((edits[i].raw if edits[i] is not None else b"") if i in edits else b.insn.raw
                         for i, b in body)
        try:
            p.cost = self.isa.cost(before, after)
        except (ValueError, OSError):
            self.stats["cost_unavailable"] += 1
            # Removing work without adding any cannot cost more. Anything else needs the model.
            if any(new is not None for new in edits.values()):
                self.stats["rejected_cost"] += 1
                return False
            return True
        if p.cost["after"] > p.cost["before"] + 1e-9:
            self.stats["rejected_cost"] += 1
            self.stats["rejected_cost_" + p.candidate.kind] += 1
            return False
        self.stats["cost_accepted"] += 1
        return True

    def certify(self, proposals):
        """Every obligation of a proposal must hold a certificate, cached or new."""
        isa, need = self.isa, {}
        prover = isa.prover_id()

        def known(key):
            entry = self.store.get(key)
            return entry is not None and (entry.get("verdict") == "accepted"
                                          or entry.get("prover") == prover)
        for p in proposals:
            for obligation, key, proof in zip(p.obligations, p.keys, p.proofs):
                if not known(key):
                    if key not in need:
                        self.stats["obligations_new"] += 1
                    need.setdefault(key, (obligation, proof, p.candidate.kind))
                else:
                    self.stats["obligations_cached"] += 1
        if need and self.certificates != "smt":
            keys = list(need)
            try:
                results = isa.certify_many([need[k][0] for k in keys], self.workdir)
            except (Unprovable, OSError) as failure:
                results = [Unprovable(str(failure))] * len(keys)
            for key, result in zip(keys, results):
                (before, after, live), proof, kind = need[key]
                record = {"before": [x.raw.hex() for x in before], "after": [x.raw.hex() for x in after],
                          "asm_before": [isa.info(x).text for x in before],
                          "asm_after": [isa.info(x).text for x in after],
                          "live_out": sorted(live & isa.tracked()), "kind": kind, "smt": proof}
                if isinstance(result, Certificate):
                    record.update(verdict="accepted", axioms=result.axioms, universal=result.universal,
                                  backend=result.backend, spec=result.spec, seconds=result.seconds,
                                  theorem_sha256=result.theorem_sha256, **result.detail)
                    self.stats["certificates_new"] += 1
                    self.stats["certificates_new_" + result.detail.get("strategy", "")] += 1
                else:
                    record.update(verdict="refused", reason=str(result)[:300], prover=prover)
                    self.stats["certificates_refused"] += 1
                self.store.put(key, record)
        out = []
        for p in proposals:
            p.certs = [self.store.get(key) for key in p.keys]
            if all(c is not None and c.get("verdict") == "accepted" for c in p.certs):
                self.stats["certified"] += 1
                self.stats["certified_" + p.candidate.kind] += 1
                out.append(p)
            elif self.certificates == "antt":
                self.stats["refused"] += 1
                self.stats["refused_" + p.candidate.kind] += 1
            else:
                # Measurement modes only: a rewrite that the solvers proved and the formal
                # model did not certify. Never the default.
                self.stats["applied_without_certificate"] += 1
                out.append(p)
        return out

    def select(self, proposals):
        """Non-overlapping rewrites, best first. A proof's context may not be rewritten either."""
        taken, used = [], {}
        for p in sorted(proposals, key=lambda p: p.gain, reverse=True):
            mine = used.setdefault(id(p.view), set())
            span = set(range(p.candidate.start, p.candidate.stop))
            if mine & span:
                self.stats["dropped_overlap"] += 1
                continue
            mine |= span
            taken.append(p)
        return taken

    def describe(self, p):
        isa = self.isa
        return {"function": p.view.fn.name, "kind": p.candidate.kind,
                "before": [b.info.text for b in p.before],
                "after": [isa.info(a).text for a in p.candidate.after],
                "live_out": sorted(p.live_out & isa.tracked()),
                "cycles": p.cost, "bytes_saved": p.gain[1],
                "obligations": [
                    {"key": key, "before": [isa.info(x).text for x in before],
                     "after": [isa.info(x).text for x in after],
                     "smt": proof, "certificate": (cert or {}).get("verdict"),
                     "axioms": (cert or {}).get("axioms"), "strategy": (cert or {}).get("strategy")}
                    for (before, after, _), key, proof, cert
                    in zip(p.obligations, p.keys, p.proofs, p.certs)]}

    # --- what was assembled is what was proved ----------------------------------
    def validate(self, old: Obj, new: Obj, asm: Assembly, expected):
        isa = self.isa
        touched = {old.function(name)[0].name for name in expected}
        referable = touched | set(expected)
        a, b = old.fingerprints(), new.fingerprints()
        if [x[:5] for x in a] != [y[:5] for y in b]:
            raise Skip("section_layout_changed")
        for x, y in zip(a, b):
            if x == y or x[0] in touched:
                continue
            name = x[0]
            # Unwind tables are regenerated by the assembler from untouched directives. They
            # must still refer to the same things.
            if name == ".eh_frame" or name.startswith(".gcc_except_table"):
                if sorted(r[1:3] for r in x[7]) != sorted(r[1:3] for r in y[7]):
                    raise Skip("unwind_references_changed")
                continue
            # A jump table: same bytes, same sites, only offsets into touched code move.
            moved = [(p, q) for p, q in zip(x[7], y[7]) if p != q]
            if (x[6] == y[6] and len(x[7]) == len(y[7])
                    and all(p[:3] == q[:3] and p[2][1] in referable for p, q in moved)):
                continue
            raise Skip(f"untouched_section_changed:{name}")
        # The same symbols, bound the same way, in the same sections. Outside touched
        # code their addresses and sizes are unchanged too.
        was, now = old.symbol_view(), new.symbol_view()
        if {x[:4] for x in was} != {x[:4] for x in now}:
            raise Skip("symbols_changed")
        if {x for x in was if x[3] not in touched} != {x for x in now if x[3] not in touched}:
            raise Skip("untouched_symbol_moved")
        functions = {f.name: f for f in asm.functions}
        for name, plan in expected.items():
            view, edits = plan["view"], plan["edits"]
            again = bind(functions[name], new, isa)
            want = []
            for i, b in enumerate(view.bound):
                if i not in edits:
                    want.append((b.insn, False))
                elif edits[i] is not None:
                    want.append((edits[i], True))
            if len(want) != len(again.bound):
                raise Skip("instruction_count")
            for (insn, exact), got in zip(want, again.bound):
                if exact:
                    if insn.raw != got.insn.raw:
                        raise Skip("assembled_bytes_differ_from_proved")
                elif not isa.same(insn, got.insn):
                    raise Skip("untouched_instruction_changed")

    def report(self):
        return {"schema": "pare.x86opt.v1", "isa": self.isa.name, "stats": dict(self.stats),
                "skipped": dict(self.skips), "seconds": {k: round(v, 4) for k, v in self.times.items()},
                "rewrites": self.rewrites}

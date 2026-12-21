"""How much of a profile memory-aware rewrites could reach: a census over a linked binary.

Input: an executable with a symbol table and callgrind's per-instruction counts for a
run of it. Each function is decoded, and three dataflow problems are solved over it:

- forward, "the bytes of this cell are in that register": made by a plain store or
  load, killed by anything that may write the cell or the register. A later read of
  the cell is then a load whose value was already at hand.
- forward, the stack pointer's distance from its value at entry, so that stack cells
  have one name however often the stack pointer moves;
- per stack store, whether every path from it overwrites or abandons the slot before
  anything can read it.

Nothing here is trusted by the optimizer. It is a measurement of headroom, under three
aliasing models that bracket what a sound rewrite could assume:

  C  a store kills every fact it is not provably disjoint from (same base, index and
     scale, disjoint displacements); a call kills everything.
  S  as C, but a stack slot of a frame whose address has not been taken on any path so
     far is not touched by a store through another pointer. A call still kills
     everything: the callee owns the outgoing-argument area, whose extent is not known.
  O  as S, but calls keep facts about a private frame and callee-saved registers. This
     is an upper bound, not a sound model.
  U  the ceiling: stack slots are never reached through another pointer, whether or not
     the frame's address was taken, and calls keep them. No machine-code analysis can
     justify this. It is what perfect knowledge of the source's aliasing would allow.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
import struct

import iced_x86 as ic

from . import x86mem
from .x86 import _info, decode_one, location
from .x86mem import Cell

FLOW = ic.FlowControl
M = ic.Mnemonic
MODELS = ("C", "S", "O", "U")
CALLER_SAVED = {"rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11"}
ALU = {getattr(M, n) for n in ("ADD", "SUB", "AND", "OR", "XOR", "CMP", "TEST", "ADC", "SBB", "IMUL")}
STEPS = 600          # instructions followed from a store before giving up on it


# --- inputs ---------------------------------------------------------------------------------

class Binary:
    """Function symbols and their bytes, from an ELF64 executable or shared object."""

    def __init__(self, raw: bytes):
        if raw[:6] != b"\x7fELF\x02\x01":
            raise ValueError("expected a 64-bit little-endian ELF file")
        shoff, = struct.unpack_from("<Q", raw, 0x28)
        shentsize, shnum, _ = struct.unpack_from("<HHH", raw, 0x3A)
        heads = [struct.unpack_from("<IIQQQQIIQQ", raw, shoff + i * shentsize) for i in range(shnum)]
        self.functions = {}
        for h in heads:
            if h[1] != 2:       # SHT_SYMTAB
                continue
            strings = heads[h[6]]
            for pos in range(h[4], h[4] + h[5], 24):
                name, info, _, shndx, value, size = struct.unpack_from("<IBBHQQ", raw, pos)
                if info & 15 != 2 or not size or not 0 < shndx < len(heads):
                    continue
                sec = heads[shndx]
                if not sec[2] & 4 or not sec[3] <= value < sec[3] + sec[5]:
                    continue
                start = strings[4] + name
                text = raw[start:raw.index(b"\0", start)].decode(errors="replace")
                at = sec[4] + value - sec[3]
                self.functions.setdefault(value, (text, raw[at:at + size]))


def callgrind_counts(path, object_suffix):
    """address -> executions, for one object of a callgrind profile written with
    --dump-instr=yes --compress-strings=no --compress-pos=no."""
    counts, mine, skip = Counter(), False, False
    with open(path) as stream:
        for line in stream:
            if line.startswith("ob="):
                mine = line.strip().endswith(object_suffix)
            elif line.startswith("calls="):
                skip = True         # the next line is the callee's inclusive cost
            elif line.startswith("0x") and mine:
                parts = line.split()
                if len(parts) >= 3:
                    if not skip:
                        counts[int(parts[0], 16)] += int(parts[2])
                    skip = False
            elif line.startswith("0x"):
                skip = False
    return counts


def total_counts(path):
    with open(path) as stream:
        for line in stream:
            if line.startswith(("summary:", "totals:")):
                return int(line.split()[1])
    raise ValueError("no totals in " + str(path))


# --- one function -----------------------------------------------------------------------------

@dataclass
class Node:
    addr: int
    insn: object
    info: object
    acc: tuple
    move: object            # ("load" | "store", full register name, exact) for a plain move
    flow: int
    target: int = -1        # index of a direct branch's target in this function
    sp: object = None       # rsp minus rsp at entry, before the instruction; None if unknown


def sp_delta(node):
    """How the instruction moves the stack pointer, or None if that is not a constant."""
    return node.info.sp_delta


def takes_frame_address(node):
    """The instruction puts an address derived from rsp where later code can use it."""
    return node.info.takes_frame


class Function:
    def __init__(self, name, addr, code):
        self.name, self.addr = name, addr
        self.nodes, at = [], addr
        decoder = ic.Decoder(64, code, ip=addr)
        for ins in decoder:
            raw = code[at - addr:at - addr + ins.len]
            if ins.is_invalid:
                break
            insn = decode_one(raw)
            insn = type(insn)(insn.raw, ins)        # keep the instruction with its real address
            move = x86mem.plain_move(ins)
            if move:
                kind, register = move
                gpr = register in x86mem.sem.REG
                exact = (ic.RegisterExt.size(register) == 8) if gpr else ins.encoding == ic.EncodingKind.LEGACY
                move = (kind, location(register), exact if kind == "store" else True,
                        ic.RegisterExt.size(register))
            self.nodes.append(Node(at, insn, _info(raw), x86mem.accesses(raw), move, ins.flow_control))
            at += ins.len
        self.complete = at == addr + len(code)
        index = {n.addr: i for i, n in enumerate(self.nodes)}
        self.indirect = False
        leaders = {0}
        for i, n in enumerate(self.nodes):
            ins = n.insn.ins
            if n.flow in (FLOW.CONDITIONAL_BRANCH, FLOW.UNCONDITIONAL_BRANCH):
                n.target = index.get(ins.near_branch_target, -1)
                if n.target >= 0:
                    leaders.add(n.target)
            if n.flow == FLOW.INDIRECT_BRANCH:
                self.indirect = True
            if n.flow not in (FLOW.NEXT, FLOW.CALL, FLOW.INDIRECT_CALL) and i + 1 < len(self.nodes):
                leaders.add(i + 1)
        starts = sorted(leaders)
        self.blocks = list(zip(starts, starts[1:] + [len(self.nodes)]))
        self.block_of = {}
        for k, (s, e) in enumerate(self.blocks):
            for i in range(s, e):
                self.block_of[i] = k
        self.succ = [self.successors(e - 1) for _, e in self.blocks]
        self.pred = defaultdict(list)
        for k, out in enumerate(self.succ):
            for t in out:
                self.pred[t].append(k)
        self.stack_offsets()

    def successors(self, i):
        n, out = self.nodes[i], []
        if n.flow in (FLOW.CONDITIONAL_BRANCH, FLOW.UNCONDITIONAL_BRANCH) and n.target >= 0:
            out.append(self.block_of[n.target])
        if n.flow in (FLOW.NEXT, FLOW.CALL, FLOW.INDIRECT_CALL, FLOW.CONDITIONAL_BRANCH) \
                and i + 1 < len(self.nodes):
            out.append(self.block_of[i + 1])
        return out

    def stack_offsets(self):
        """rsp relative to its value at entry, where every path agrees on it."""
        entry = {0: 0}
        work = [0]
        bad = set()
        while work:
            k = work.pop()
            sp = entry[k]
            s, e = self.blocks[k]
            for i in range(s, e):
                self.nodes[i].sp = sp
                if sp is not None:
                    delta = sp_delta(self.nodes[i])
                    sp = None if delta is None else sp + delta
            for t in self.succ[k]:
                if t not in entry:
                    entry[t] = sp
                    work.append(t)
                elif entry[t] != sp and t not in bad:
                    bad.add(t)
                    entry[t] = None
                    work.append(t)
        self.frame_known = all(n.sp is not None for n in self.nodes)

    def cell(self, node, cell):
        """A stack cell by its distance from the stack pointer at entry, so that it keeps
        one name. Other cells as written."""
        if cell is not None and cell.stack and node.sp is not None:
            return Cell("frame", "", 0, node.sp + cell.disp, cell.size)
        return cell


# --- available values -------------------------------------------------------------------------

@dataclass(frozen=True)
class Fact:
    holder: str             # the register whose low bytes are the cell's
    origin: str             # "store" or "load"
    exact: bool             # loading the cell into the holder would change nothing
    block: int              # where it was made; -1 once paths with different sources meet


def private(cell):
    return cell.base == "frame" or cell.stack


def transfer(fn, node, state, escaped, model):
    """The facts after `node`. `state` is not modified."""
    ins = node.insn.ins
    out = dict(state)
    call = node.flow in (FLOW.CALL, FLOW.INDIRECT_CALL)
    writes = [fn.cell(node, a.cell) for a in node.acc if a.write]
    opaque = (ins.is_string_instruction or node.info.barrier and not call
              and node.flow not in (FLOW.RETURN, FLOW.INDIRECT_BRANCH))
    if call:
        keep = model == "U" or model == "O" and not escaped
        out = {c: f for c, f in out.items()
               if keep and private(c) and f.holder not in CALLER_SAVED
               and not f.holder.startswith(("zmm", "k", "st", "mm", "tmm"))}
        return out
    if opaque or any(w is None for w in writes):
        out = {}
    for w in writes:
        if w is None:
            continue
        for c in list(out):
            if c.frame == w.frame:
                dead = c.overlaps(w)
            elif model == "C":
                dead = True
            else:
                # A private frame is out of reach of other pointers. Everything else may alias.
                dead = not ((private(c) or private(w)) and (model == "U" or not escaped))
            if dead:
                del out[c]
    defs = set(node.info.defs)
    if "rsp" in defs and sp_delta(node) is None:
        out = {c: f for c, f in out.items() if not private(c)}
    elif "rsp" in defs and node.sp is None:
        out = {c: f for c, f in out.items() if not c.stack}
    if defs:
        out = {c: f for c, f in out.items()
               if f.holder not in defs and c.base not in defs and c.index not in defs}
    if node.move and len(node.acc) == 1 and node.acc[0].cell is not None:
        kind, holder, exact, width = node.move
        cell = fn.cell(node, node.acc[0].cell)
        if cell.size == width and holder not in (cell.base, cell.index) and holder != "rsp":
            if kind == "store" or cell not in out:
                out[cell] = Fact(holder, kind, exact, node.block)
    return out


def meet(states):
    states = [s for s in states if s is not None]
    if not states:
        return None
    out = {}
    for cell, fact in states[0].items():
        others = [s.get(cell) for s in states[1:]]
        if all(o is not None and o.holder == fact.holder for o in others):
            same = all(o == fact for o in others)
            out[cell] = fact if same else Fact(
                fact.holder, fact.origin if all(o.origin == fact.origin for o in others) else "mixed",
                fact.exact and all(o.exact for o in others), -1)
    return out


def available(fn, model):
    """The facts before each instruction, and whether a frame address may have been taken."""
    for k, (s, e) in enumerate(fn.blocks):
        for i in range(s, e):
            fn.nodes[i].block = k
    n = len(fn.blocks)
    # A block that only an indirect jump can reach starts from nothing.
    start = [None] * n
    start[0] = {}
    for k in range(1, n):
        if not fn.pred[k]:
            start[k] = {}
    esc_in = [False] * n
    out_state, esc_out = [None] * n, [False] * n
    changed = True
    while changed:
        changed = False
        for k, (s, e) in enumerate(fn.blocks):
            preds = fn.pred[k]
            if preds:
                state = meet([out_state[p] for p in preds] + ([{}] if k == 0 else []))
                escaped = any(esc_out[p] for p in preds)
            else:
                state, escaped = {}, False
            if state is None:
                continue
            if fn.indirect and not preds:
                escaped = True      # unknown history
            start[k], esc_in[k] = state, escaped
            for i in range(s, e):
                node = fn.nodes[i]
                escaped = escaped or takes_frame_address(node)
                state = transfer(fn, node, state, escaped, model)
            if state != out_state[k] or escaped != esc_out[k]:
                out_state[k], esc_out[k] = state, escaped
                changed = True
    before = [None] * len(fn.nodes)
    for k, (s, e) in enumerate(fn.blocks):
        state, escaped = start[k], esc_in[k]
        for i in range(s, e):
            node = fn.nodes[i]
            before[i] = (state, escaped)
            if state is not None:
                escaped = escaped or takes_frame_address(node)
                state = transfer(fn, node, state, escaped, model)
    return before


# --- liveness, for folding --------------------------------------------------------------------

def liveness(fn):
    """Registers live after each instruction, with everything live wherever control leaves."""
    universe = set()
    for node in fn.nodes:
        universe |= node.info.uses | node.info.defs
    everything = frozenset(universe)
    live_in = [frozenset()] * len(fn.blocks)
    live_after = [everything] * len(fn.nodes)
    changed = True
    while changed:
        changed = False
        for k in range(len(fn.blocks) - 1, -1, -1):
            s, e = fn.blocks[k]
            last = fn.nodes[e - 1]
            leaves = (last.flow in (FLOW.RETURN, FLOW.INDIRECT_BRANCH, FLOW.EXCEPTION, FLOW.INTERRUPT)
                      or last.flow in (FLOW.CONDITIONAL_BRANCH, FLOW.UNCONDITIONAL_BRANCH) and last.target < 0
                      or last.flow in (FLOW.NEXT, FLOW.CALL, FLOW.INDIRECT_CALL, FLOW.CONDITIONAL_BRANCH)
                      and e == len(fn.nodes))
            live = set(everything) if leaves else set()
            for t in fn.succ[k]:
                live |= live_in[t]
            for i in range(e - 1, s - 1, -1):
                node = fn.nodes[i]
                live_after[i] = frozenset(live)
                if node.info.barrier:
                    live = set(everything)
                else:
                    live = set(node.info.uses) | (live - node.info.kills)
            if frozenset(live) != live_in[k]:
                live_in[k] = frozenset(live)
                changed = True
    return live_after


def foldable(fn, i, live_after):
    """"adjacent" or "block" if the load at `i` feeds one later ALU instruction of its block as
    a source and is then dead, with nothing between that could change the cell."""
    node = fn.nodes[i]
    if not node.move or node.move[0] != "load" or node.move[3] not in (4, 8):
        return None
    ins = node.insn.ins
    if ins.op0_register not in x86mem.sem.REG or len(node.acc) != 1 or node.acc[0].cell is None:
        return None
    tmp, cell = node.move[1], node.acc[0].cell
    _, end = fn.blocks[fn.block_of[i]]
    for j in range(i + 1, end):
        other = fn.nodes[j]
        use = other.insn.ins
        if tmp in other.info.uses:
            ok = (use.mnemonic in ALU and use.op_count == 2 and not other.acc
                  and use.op1_kind == ic.OpKind.REGISTER and use.op1_register == ins.op0_register
                  and use.op0_kind == ic.OpKind.REGISTER and location(use.op0_register) != tmp
                  and tmp not in live_after[j])
            return ("adjacent" if j == i + 1 else "block") if ok else None
        if (other.info.barrier or any(a.write for a in other.acc) or tmp in other.info.defs
                or {cell.base, cell.index} & other.info.defs):
            return None
    return None


# --- dead stack stores ------------------------------------------------------------------------

def dead_store(fn, i, escaped, calls_read):
    """Every path from the store at `i` overwrites its slot, or returns, before anything can
    read it. Only for a slot of the function's own frame whose address was never taken."""
    node = fn.nodes[i]
    if escaped or not fn.frame_known or len(node.acc) != 1 or not node.acc[0].write or node.acc[0].read:
        return False
    cell = fn.cell(node, node.acc[0].cell)
    if cell is None or cell.base != "frame" or cell.disp + cell.size > 0:
        return False
    seen, work, steps = set(), [i + 1], 0
    while work:
        j = work.pop()
        if j in seen:
            continue
        seen.add(j)
        steps += 1
        if steps > STEPS or j >= len(fn.nodes):
            return False
        other = fn.nodes[j]
        if takes_frame_address(other):
            return False
        if other.flow in (FLOW.CALL, FLOW.INDIRECT_CALL):
            if calls_read:
                return False
        elif other.info.barrier and other.flow != FLOW.RETURN or other.insn.ins.is_string_instruction:
            return False
        covered = False
        for a in other.acc:
            c = fn.cell(other, a.cell)
            if c is None:
                if a.read:
                    return False
                continue
            if c.base != "frame":
                continue        # another pointer cannot reach a private frame
            if a.read and c.overlaps(cell):
                return False
            if a.write and a.certain and c.covers(cell):
                covered = True
        if covered or other.flow == FLOW.RETURN:
            continue
        if other.flow == FLOW.INDIRECT_BRANCH:
            return False
        if other.flow in (FLOW.CONDITIONAL_BRANCH, FLOW.UNCONDITIONAL_BRANCH):
            if other.target < 0:
                continue        # a tail call: the frame is gone
            work.append(other.target)
            if other.flow == FLOW.CONDITIONAL_BRANCH:
                work.append(j + 1)
        else:
            work.append(j + 1)
    return True


# --- the census -------------------------------------------------------------------------------

def census(binary_path, profile_path, object_suffix="bench_bin"):
    binary = Binary(open(binary_path, "rb").read())
    counts = callgrind_counts(profile_path, object_suffix)
    out = {"total_ir": total_counts(profile_path), "binary_ir": sum(counts.values()),
           "classes": {m: Counter() for m in MODELS}, "context": Counter(), "sites": {m: Counter() for m in MODELS},
           "top": []}
    context, top = out["context"], []
    for addr, (name, code) in sorted(binary.functions.items()):
        hot = sum(counts.get(a, 0) for a in range(addr, addr + len(code)))
        if not hot:
            continue
        fn = Function(name, addr, code)
        if not fn.complete:
            context["undecodable_ir"] += hot
            continue
        live_after = liveness(fn)
        for i, node in enumerate(fn.nodes):
            weight = counts.get(node.addr, 0)
            if not weight:
                continue
            reads = [a for a in node.acc if a.read]
            writes = [a for a in node.acc if a.write]
            context["mem_read_ir"] += weight * bool(reads)
            context["mem_write_ir"] += weight * bool(writes)
            stack = lambda xs: any(a.cell is not None and a.cell.stack for a in xs)  # noqa: E731
            context["stack_read_ir"] += weight * stack(reads)
            context["stack_write_ir"] += weight * stack(writes)
            if node.move and node.move[0] == "load":
                context["plain_load_ir"] += weight
                context["plain_stack_load_ir"] += weight * stack(reads)
            if node.move and node.move[0] == "store":
                context["plain_store_ir"] += weight
                context["plain_stack_store_ir"] += weight * stack(writes)
            kind = foldable(fn, i, live_after)
            if kind:
                for m in MODELS:
                    out["classes"][m]["fold." + kind] += weight
                    out["sites"][m]["fold." + kind] += 1
        for m in MODELS:
            before = available(fn, m)
            classes, sites = out["classes"][m], out["sites"][m]
            for i, node in enumerate(fn.nodes):
                weight = counts.get(node.addr, 0)
                state, escaped = before[i]
                if not weight or state is None:
                    continue
                rmw = any(a.read and a.write for a in node.acc)
                for a in node.acc:
                    cell = fn.cell(node, a.cell)
                    if not a.read or rmw or cell is None or cell not in state:
                        continue
                    fact = state[cell]
                    source = {"store": "s2l", "load": "rl"}.get(fact.origin, "mixed")
                    if node.move and node.move[0] == "load":
                        same = fact.holder == node.move[1] and fact.exact
                        how = "remove" if same else "forward"
                    else:
                        how = "operand"
                    where = "stack" if private(cell) else "other"
                    scope = "local" if fact.block == node.block else "cross"
                    key = f"{source}.{how}.{where}.{scope}"
                    classes[key] += weight
                    sites[key] += 1
                    if m == "S":
                        top.append((weight, fn.name, hex(node.addr), key, node.info.text))
                if (m != "C" and len(node.acc) == 1 and node.acc[0].write and not node.acc[0].read
                        and "rsp" not in node.info.defs):
                    if dead_store(fn, i, escaped and m != "U", calls_read=m == "S"):
                        classes["dead_store.stack"] += weight
                        sites["dead_store.stack"] += 1
                        if m == "S":
                            top.append((weight, fn.name, hex(node.addr), "dead_store.stack", node.info.text))
    top.sort(reverse=True)
    out["top"] = top[:40]
    out["classes"] = {m: dict(c) for m, c in out["classes"].items()}
    out["sites"] = {m: dict(c) for m, c in out["sites"].items()}
    out["context"] = dict(context)
    return out

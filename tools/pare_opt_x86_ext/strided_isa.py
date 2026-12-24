#!/usr/bin/env python3
"""The eight AVX2 instructions that load elements from places of their own: what they do, for the proofs, and two witnesses for it.

    python3 -B tools/pare_opt_x86_ext/strided_isa.py [--no-model] [--trials N]

Lane i of the destination takes the element at base + sext64(index[i]) * scale + displacement if the highest bit of lane i of the mask is
set, and stays otherwise. The mask register is zero afterwards, and so is everything of the destination above the last lane. A processor
raises #UD if two of destination, index and mask are the same register; here such an instruction has no meaning at all.

Every lane that may be loaded asks the memory for permission (`RegionEnv.load`), also if its mask is a symbol. A lane whose mask is the
constant 0 asks for nothing.

`install` puts the rules into the executor of this package and lets the comparison with iced-x86 count the lanes. `against_cpu` compares
the formulas with this processor, `against_model` the processor with Anthropic's x86-model. Those are tests on chosen numbers, no proofs.

To be folded into `machine.py` when the tracks are merged.
"""
import argparse
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import iced_x86 as iced  # noqa: E402
import z3 as z  # noqa: E402
from pare_opt_x86_ext import machine  # noqa: E402
from pare_opt_x86_ext.machine import M, X  # noqa: E402
from pare_x86_core.solver import Reject, bv, from_bytes, require  # noqa: E402

R, NUMBER = iced.Register, iced.RegisterExt.number
# {mnemonic: (bits of an index, bits of an element)}
KINDS = {M.VPGATHERDD: (32, 32), M.VPGATHERDQ: (32, 64), M.VPGATHERQD: (64, 32), M.VPGATHERQQ: (64, 64),
         M.VGATHERDPS: (32, 32), M.VGATHERDPD: (32, 64), M.VGATHERQPS: (64, 32), M.VGATHERQPD: (64, 64)}


def _bits(reg):
    return 8 * iced.RegisterExt.size(reg)


def count(ins):
    """How many elements the instruction loads at most"""
    index, element = KINDS[ins.mnemonic]
    return min(_bits(ins.op0_register) // element, _bits(ins.memory_index) // index)


def distinct(ins):
    """No two of destination, index and mask are the same register."""
    return len({NUMBER(r) for r in (ins.op0_register, ins.memory_index, ins.op2_register)}) == 3


def _rule(signed=True, clear=True, above=True):
    """The arguments are for `wrong` only."""
    def run(st, ins):
        w, element = KINDS[ins.mnemonic]
        require(ins.encoding == iced.EncodingKind.VEX and ins.is_vsib and ins.op_count == 3, "not a gather of AVX2")
        require(distinct(ins), "#UD: two of destination, index and mask are the same register")
        require(ins.segment_prefix == R.NONE, "segment override")
        require(iced.RegisterExt.is_gpr64(ins.memory_base) and ins.memory_base != R.RSP, "a gather needs a base register of 64 bits that is not rsp")
        require(iced.MemorySizeExt.size(ins.memory_size) * 8 == element, "element width")
        base, n = st.reg(ins.memory_base) + bv(ins.memory_displacement), count(ins)
        old, masks = X.lanes(st.vreg(ins.op0_register), element), X.lanes(st.vreg(ins.op2_register), element)
        places, out = X.lanes(st.vreg(ins.memory_index), w)[:n], []
        for i in range(n):
            wanted = z.simplify(X.msb(masks[i]))
            if z.is_false(wanted):
                out.append(old[i])
                continue
            index = places[i] if w == 64 else (z.SignExt if signed else z.ZeroExt)(32, places[i])
            st.trace.mem.append(("r", element // 8))
            got = st.env.load(st, st.tidy(base + index * bv(ins.memory_index_scale)), element // 8, 1, ins.ip)
            out.append(got if z.is_true(wanted) else z.If(wanted, got, old[i]))
        out += [bv(0, element) if above else x for x in old[n:]]
        st.set_vreg(ins.op0_register, from_bytes(out), True)
        if clear:
            st.set_vreg(ins.op2_register, bv(0, _bits(ins.op2_register)), True)
        else:
            st.set_vreg(ins.op2_register, from_bytes(masks), True)
        return X._fall(ins)
    return run


RULES = dict.fromkeys(KINDS, _rule())
_one_place = X.footprint


def footprint(ins, trace):
    """iced-x86 lists the memory of a gather once, with a vector as its index. The rule loads one element after the other."""
    if ins.mnemonic in KINDS:
        one = ("r", iced.MemorySizeExt.size(ins.memory_size))
        require(len(trace.mem) <= count(ins) and all(m == one for m in trace.mem), "a gather loads more than its lanes")
        whole, trace = trace, X.Trace()
        for name in X.Trace.__slots__:
            setattr(trace, name, getattr(whole, name))
        trace.mem = [one]
    return _one_place(ins, trace)


def install():
    """The mnemonics that had no rule before and have one from here now"""
    new = {m for m in RULES if m not in X._EXEC}
    for m in new:
        X._EXEC[m] = RULES[m]
    X.footprint = footprint
    return new


ADDED = install()


def wrong():
    """Rules with one mistake each, for the tests: `against_cpu` has to notice every one of them."""
    return {"an index without a sign": dict.fromkeys(KINDS, _rule(signed=False)), "a mask that stays": dict.fromkeys(KINDS, _rule(clear=False)),
            "old elements above the last lane": dict.fromkeys(KINDS, _rule(above=False))}


# -- all forms ----------------------------------------------------------------------------------------------------------

def encode(ins):
    e = iced.Encoder(64)
    e.encode(ins, 0)
    return bytes(e.take_buffer())


def codes():
    """[(encoding, class of the destination and the mask, class of the index)]: both sizes of all eight"""
    out = []
    for name in sorted(dir(iced.Code)):
        if name.startswith("VEX_") and "GATHER" in name:
            size, place, _ = name.split("_")[-3:]
            out.append((getattr(iced.Code, name), size, "YMM" if place[-1] == "Y" else "XMM"))
    require(len(out) == 16, "sixteen forms of gathers")
    return out


REGISTERS = ((1, "RCX", 2, 3), (9, "R13", 14, 8), (15, "RBP", 0, 10), (6, "R12", 5, 4))


def form(code, size, index, scale, disp, regs=REGISTERS[0]):
    d, base, i, m = regs
    where = iced.MemoryOperand(getattr(R, base), getattr(R, f"{index}{i}"), scale, disp, 8 if disp or base in ("RBP", "R13") else 0)
    return iced.Instruction.create_reg_mem_reg(code, getattr(R, f"{size}{d}"), where, getattr(R, f"{size}{m}"))


def forms(registers=REGISTERS, displacements=(0, -56, 0x1234)):
    """Every form with every scale; the other choices take turns."""
    out = []
    for code, size, index in codes():
        for scale in (1, 2, 4, 8):
            for k in range(3):
                n = len(out)
                out.append(encode(form(code, size, index, scale, displacements[k], registers[(n + n // 4) % len(registers)])))
    return out


def repeated():
    """{name: bytes}: every form with two equal registers. All of them raise #UD."""
    out = {}
    for code, size, index in codes():
        for what, regs in (("destination = mask", (1, "RCX", 2, 1)), ("destination = index", (1, "RCX", 1, 3)), ("mask = index", (1, "RCX", 3, 3))):
            raw = encode(form(code, size, index, 4, 0, regs))
            out[f"{X.MNEMONIC[iced.OpCodeInfo(code).mnemonic].lower()} {size.lower()} {index.lower()}: {what}"] = raw
    return out


def decode(raw, ip=0, checked=True):
    """`checked=False`: iced-x86 calls an instruction invalid that repeats a register; then it does not."""
    d = iced.Decoder(64, raw, iced.DecoderOptions.NONE if checked else iced.DecoderOptions.NO_INVALID_CHECK, ip=ip)
    return d.decode()


# -- this processor -----------------------------------------------------------------------------------------------------

def aim(ins, state, rng, base, page=4096, stray=False, mask=None, room=None):
    """Registers for which every selected lane lies in the page at `base`, as far left and right as the scale allows, and now and then at
    the very end of it. `stray`: lanes that are not selected point elsewhere, to pages that cannot be read or to no address at all.
    `room`: all lanes lie in so many bytes from the middle of the page."""
    w, element = KINDS[ins.mnemonic]
    scale, n, size = ins.memory_index_scale, count(ins), element // 8
    low, high = (0, page - size) if room is None else (page // 2, page // 2 + room - size)
    # Around this index: any number of its width, so also the ones whose product with the scale wraps around
    centre = rng.choice((0, 0, -1, 7, -(1 << w - 1) + 4096, (1 << w - 1) - 4097, rng.randrange(-(1 << w - 1) + 4096, (1 << w - 1) - 4096)))
    middle = (low + high) // 2
    state[X.GPR_NAMES[NUMBER(ins.memory_base)]] = (base + middle - centre * scale - ins.memory_displacement) & X.MASK64
    chosen = [rng.random() < 0.6 for _ in range(n)] if mask is None else mask[:n]
    old = state[f"ymm{NUMBER(ins.memory_index)}"]
    index, bits = old >> w * n << w * n, state[f"ymm{NUMBER(ins.op2_register)}"]
    for i in range(n):
        least, most = -((middle - low) // scale), (high - middle) // scale
        step = rng.choice((least, most, 0, rng.randrange(least, most + 1), rng.randrange(least, most + 1)))
        at = centre + step
        if stray and not chosen[i]:
            at = rng.choice((centre + rng.choice((-1, 1)) * (page * 3 // 2 // scale), rng.randrange(-(1 << w - 1), 1 << w - 1)))
        at &= (1 << w) - 1
        index |= at << w * i
        top = 1 << element * (i + 1) - 1
        bits = bits | top if chosen[i] else bits & ~top
    state[f"ymm{NUMBER(ins.memory_index)}"], state[f"ymm{NUMBER(ins.op2_register)}"] = index, bits
    return chosen


def against_cpu(raws=None, trials=12, seed=0, rules=None):
    """Every form on random registers and memory. Half of the runs have unselected lanes that point to pages which cannot be read. There
    the formulas are asked for these very registers; else once for all registers."""
    mc = machine.binary_check.private("pare_x86_core.model_check")
    mc.X = X
    cpu, out = mc.Machine(), {"instructions": 0, "runs": 0, "strays": 0, "partial": 0, "negative": 0, "mismatches": []}
    before = {m: X._EXEC[m] for m in KINDS}
    X._EXEC.update(rules or {})
    try:
        for raw in raws if raws is not None else forms():
            ins, rng = decode(raw, cpu.ip), random.Random(f"{seed}:{raw.hex()}")
            cpu.install(raw)
            any_state = mc.Model(ins)
            out["instructions"] += 1
            for t in range(trials):
                state, stray = mc._random_state(rng), t % 2 == 1
                state["rsp"] = cpu.data + 2048
                chosen = aim(ins, state, rng, cpu.data, stray=stray)
                memory = rng.randbytes(4096)
                try:
                    want, after = (mc.Model(ins, state) if stray else any_state).predict(state, memory, cpu.data)
                except Reject as why:  # a wrong rule can go to addresses where nothing is
                    out["mismatches"].append(f"{ins} {raw.hex()}: {why}")
                    break
                got, stored = cpu.run(state, memory)
                w = KINDS[ins.mnemonic][0]
                out["runs"] += 1
                out["strays"] += stray and not all(chosen)
                out["partial"] += any(chosen) and not all(chosen)
                out["negative"] += any(state[f"ymm{NUMBER(ins.memory_index)}"] >> w * i + w - 1 & 1 and c for i, c in enumerate(chosen))
                bad = [n for n, (v, known) in want.items() if (got[n] ^ v) & known]
                if bad or stored != after:
                    out["mismatches"].append(f"{ins} {raw.hex()}: {bad or 'memory'}")
                    break
    finally:
        X._EXEC.update(before)
        cpu.close()
    return out


_CHILD = """
import os, signal, sys
sys.path.insert(0, sys.argv[1])
from pare_opt_x86_ext import machine
from pare_x86_core import model_check
machine.quiet()
cpu = model_check.Machine()
state = {n: cpu.data + 1024 for n in model_check.X.GPR_NAMES} | {f"ymm{i}": 0 for i in range(16)} | {f: 0 for f in model_check.STATUS}
for raw in sys.stdin.read().split():
    child = os.fork()
    if not child:
        cpu.install(bytes.fromhex(raw))
        cpu.run(state, bytes(4096))
        os._exit(0)
    status = os.waitpid(child, 0)[1]
    print(signal.Signals(os.WTERMSIG(status)).name if os.WIFSIGNALED(status) else "ran")
"""


def signals(raws):
    """What becomes of each of these instructions on this processor: "ran" or the name of a signal"""
    from pare_x86_core import model_check
    run = model_check.run_isolated(_CHILD, " ".join(r.hex() for r in raws).encode(), args=[str(ROOT / "tools")])
    require(run.returncode == 0, f"the child failed: {run.stderr[-400:]}")
    out = run.stdout.decode() if isinstance(run.stdout, bytes) else run.stdout
    return out.split()


# -- x86-model ----------------------------------------------------------------------------------------------------------

ROOM = 256  # bytes of memory that the model gets to see
MORE = """use X86.Machine.Prog.Exit.{raise}
use X86.State.Interrupt.Exception.{invalidOpcode}
use X86.State.Segment
use X86.State.Segment.CodeSize.{code64}
use X86.State.Segment.SegmentKind.{codeSegment}
use X86.State.Translation.{Translation}
use X86.State.Translation.Translation.{ok}
use X86.Std.List
use X86.Base.Bits.{Byte}
use X86.Init.{subNat, ◌-◌, mulNat, ◌*◌}
"""
ANSWERS = """resolve0 (ask (Req.translate la _) k) = resolve0 (k (ok (Bits.toNat la)))
resolve0 (ask (Req.load loc) k) = resolve0 (k (Bits.ofBytes (8 * List.length loc) (List.map window loc)))
resolve0 (ask q k) = ask q λ x. resolve0 (k x)"""
WINDOW = """
-- The memory: address a holds byte a - {start}. Linear addresses are physical ones here.
unfoldable pub window : Nat → Byte
window a = Bits.lane (0x{data} # {bits}) 8 (a - {start})
"""
# 64-bit mode, addresses without tags, no alignment checks
MODE = """  cr0.pe = true; cr0.am = false; systemFlags.vm = false; efer.lma = true; efer.uaie = false; cr3.lamU57 = false; cr3.lamU48 = false;
  cr4.la57 = false; cr4.lass = false; cr4.lamSup = false; cs.kind = codeSegment code64 true false;
  cr0.em = false;"""


def _module(claims, memory, start):
    """AnTT source: one claim for each (bytes of an instruction, state before, state after or None for #UD)."""
    from pare_x86_audit import isa_x86model_check as formal
    names = ("ymm1", "ymm2", "ymm3")
    shown = ["Bits.field (Table.get t.gpr rcx) 0 64"] + [f"Bits.field (Table.get t.vec ({r[3:]} # 5)) 0 256" for r in names]
    text = formal.HEAD.replace("SHOWN", ", ".join(shown)).replace("ZMM", "false")

    def swap(text, old, new):
        require(text.count(old) == 1, f"the text for AnTT has changed: {old!r}")
        return text.replace(old, new)
    text = swap(text, "\nunfoldable pub resolve0", MORE + WINDOW.format(start=start, data=memory[::-1].hex(), bits=8 * len(memory)) + "\nunfoldable pub resolve0")
    text = swap(text, "resolve0 (ask q k) = ask q λ x. resolve0 (k x)", ANSWERS)
    text = swap(text, "then k (exit _) = []", "then k (exit (raise invalidOpcode)) = [ 6 ]\nthen k (exit _) = []")
    text = swap(text, "  cr0.em = false;", MODE)
    claim = swap(formal.CLAIM, "Unfold.all resolve0", "Unfold.all resolve0 window")
    features = ", ".join("Feature." + f for f in formal.FEATURES)
    for k, (raw, state, after) in enumerate(claims):
        gpr = f"Table.set (r.gpr) rcx (0x{state['rcx']:x} # 64)"
        vec = "r.vec"
        for r in names:
            vec = f"Table.set ({vec}) ({r[3:]} # 5) (0x{state[r]:x} # 512)"
        code = f"decodeBytes (baseline Mode.long64 [ {features} ]) [ {', '.join(f'0x{x:02X} # 8' for x in raw)} ]"
        want = "6" if after is None else ", ".join(f"0x{after[r]:x}" for r in ("rcx", *names))
        text += claim.format(k=k, gpr=gpr, vec=vec, code=code, want=want)
    return text


def _claims(cpu, lines, rng, memory):
    from pare_x86_core import model_check
    out = []
    for k, raw in enumerate(lines):
        ins = decode(raw, cpu.ip)
        state = model_check._random_state(rng)
        state["rsp"] = cpu.data + 64
        n = count(ins)
        mask = [True] * n if k % 4 == 3 else [False] * n if k % 16 == 6 else [bool(rng.getrandbits(1) ^ (i == k % n)) for i in range(n)]
        aim(ins, state, rng, cpu.data, mask=mask, room=ROOM)
        cpu.install(raw)
        after, _ = cpu.run(state, memory)
        out.append((raw, state, after))
    return out


def against_model(lines=None, per_module=8, seed=0, timeout=560, verify_core=True):
    """Every form with every scale, with other registers, once: the processor runs it and x86-model has to come to the same registers. Then
    the 48 forms with repeated registers: x86-model has to raise #UD. And one wrong bit for each kind of claim, which it has to refuse.
    {"agree": how many, "ud": how many, "errors": {module: text}, "refused": [bool], "axioms": text}"""
    from pare_x86_core import model_check
    from pare_x86_model_engine.antt_runner import run_antt_project
    if lines is None:
        lines = [encode(form(code, size, index, scale, (0, 24, -40)[k % 3])) for k, (code, size, index) in enumerate(codes()) for scale in (1, 2, 4, 8)]
    rng, cpu = random.Random(f"model:{seed}"), model_check.Machine()
    memory = rng.randbytes(4096)
    seen, start = memory[2048:2048 + ROOM], cpu.data + 2048
    try:
        claims = _claims(cpu, lines, rng, memory)
    finally:
        cpu.close()
    ud = [(raw, claims[0][1], None) for raw in repeated().values()]
    modules = {}
    for name, some in (("Agree", claims), ("Repeated", ud)):
        for i in range(0, len(some), per_module):
            modules[f"{name}{i // per_module}"] = _module(some[i:i + per_module], seen, start)
    result = run_antt_project("PareGather", modules, verify_core=verify_core, jobs=1, timeout=timeout)
    raw, state, after = claims[0]
    spoiled = {"Bit": [(raw, state, {**after, "ymm1": after["ymm1"] ^ 1})], "Mask": [(raw, state, {**after, "ymm3": 1 << 127})],
               "Ran": [(ud[0][0], state, after)], "Raised": [(raw, state, None)]}
    control = run_antt_project("PareGatherControl", {k: _module(v, seen, start) for k, v in spoiled.items()}, verify_core=False, jobs=1, timeout=timeout)
    errors = dict(result.errors or {})
    if not result.passed and not errors:
        errors["all"] = "not checked: " + result.antt_output[-1200:]
    return {"agree": len(claims), "ud": len(ud), "errors": errors, "passed": bool(result.passed), "axioms": result.axioms,
            "refused": ["agrees0" in (control.errors or {}).get(k, "") for k in spoiled]}


def main(argv):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--no-model", action="store_true"), a.add_argument("--trials", type=int, default=12)
    a = a.parse_args(argv)
    machine.quiet()
    began, row = time.time(), against_cpu(trials=a.trials)
    print(f"processor: {row['runs']} runs of {row['instructions']} encodings ({row['partial']} with partial masks, {row['negative']} with negative indices, {row['strays']} with lanes that must not be read), "
          f"{len(row['mismatches'])} differ from the formulas, {time.time() - began:.0f} s", *row["mismatches"][:20], sep="\n  ", flush=True)
    ok, names = not row["mismatches"], repeated()
    got = signals(names.values())
    ran = [n for n, s in zip(names, got) if s != "SIGILL"]
    print(f"repeated registers: SIGILL for {len(got) - len(ran)} of {len(names)}", *ran, sep="\n  ", flush=True)
    ok &= not ran and len(got) == len(names)
    if not a.no_model:
        began, row = time.time(), against_model()
        print(f"x86-model: {row['agree']} claims about registers and {row['ud']} about #UD, {'all accepted' if row['passed'] else 'NOT ALL ACCEPTED'}, axioms {row['axioms']}, "
              f"wrong claims refused {sum(row['refused'])} of {len(row['refused'])}, {time.time() - began:.0f} s", *(f"{k}: {v[:1500]}" for k, v in row["errors"].items()), sep="\n  ")
        ok &= row["passed"] and all(row["refused"])
    return 0 if ok else 1


if __name__ == "__main__":
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    sys.exit(main(sys.argv[1:]))

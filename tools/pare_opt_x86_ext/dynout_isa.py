#!/usr/bin/env python3
"""VC-0: what the instructions in the blocks of `evis_vec_dynout.cpp` do, asked of this processor and of Anthropic's x86-model.

    python3 -B tools/pare_opt_x86_ext/dynout_isa.py [--no-model] [--trials N] [survey ...]

The executor of these proofs has a formula for all of them already. `install` adds one form of an instruction that it refused: MOVZX from the
second byte of a register (`movzx edx, dh`), which LLVM likes for the upper half of a mask of 16 bits. What was missing are lines for x86-model: it
had never been asked about POPCNT, TZCNT, RORX, BZHI, the shifts of BMI2, CMOVcc and a few more, and about no store at all. `against_model` asks
for all of these. A claim about a store lists every byte that the instruction writes, with its address, in order: nothing is written besides.

`against_cpu` compares the formulas with this processor, `against_model` and `stores_against_model` this processor with x86-model. Those are
tests on chosen numbers, no proofs. Every kind of claim is also made with one wrong bit, and then has to be refused.

To be folded into `meaning.py` when the tracks are merged.
"""
import argparse
import functools
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import iced_x86 as iced  # noqa: E402
from pare_opt_x86_ext import kernels, machine, meaning  # noqa: E402
from pare_opt_x86_ext.machine import X  # noqa: E402
from pare_x86_core import solver  # noqa: E402
from pare_x86_core.solver import extract, require  # noqa: E402

# What compaction, expansion and copies are made of. These are asked about even if no block at hand has one of them.
NEEDED = ("popcnt", "tzcnt", "rorx", "vpermd", "vpshufb", "vpunpcklbw", "vpunpckhbw", "vmovq", "vmovd", "vpmovmskb", "vmovmskps", "shrx", "shlx", "bzhi", "vpermps")
FORMS = ("popcnt eax, ecx", "popcnt rax, rcx", "popcnt eax, dword ptr [rsi]", "tzcnt eax, ecx", "tzcnt rax, rcx", "tzcnt ax, cx", "rorx eax, ecx, 13", "rorx rax, rcx, 41", "rorx rax, rcx, 0",
         "vpermd ymm1, ymm2, ymm3", "vpermd ymm1, ymm2, ymmword ptr [rsi]", "vmovaps ymm1, ymmword ptr [rsi]", "vpermps ymm1, ymm2, ymmword ptr [rsi]", "vpshufb xmm1, xmm2, xmm3", "vpshufb xmm1, xmm2, xmmword ptr [rsi]", "vpshufb ymm1, ymm2, ymm3",
         "vpunpcklbw xmm1, xmm2, xmm3", "vpunpcklbw ymm1, ymm2, ymm3", "vpunpckhbw xmm1, xmm2, xmm3", "vpunpckhbw ymm1, ymm2, ymm3", "vpunpcklwd ymm1, ymm2, ymm3", "vpunpckhwd ymm1, ymm2, ymm3",
         "vmovq xmm1, qword ptr [rsi]", "vmovq xmm1, rcx", "vmovq rcx, xmm1", "vmovd xmm1, ecx", "vmovd ecx, xmm1", "shrx rax, rcx, rdx", "shrx eax, ecx, edx", "shlx rax, rcx, rdx", "bzhi rax, rcx, rdx", "bzhi eax, ecx, edx",
         "vpmovmskb eax, xmm1", "vpmovmskb eax, ymm1", "vmovmskps eax, ymm1", "movzx eax, ah", "movzx eax, ch", "movzx ecx, bh", "movzx edx, dh", "movzx eax, cl")
STORES = ("vmovq qword ptr [rdx], xmm1", "vmovd dword ptr [rdx], xmm1", "vmovdqu xmmword ptr [rdx], xmm1", "vmovdqu ymmword ptr [rdx], ymm1", "vmovups xmmword ptr [rdx], xmm1",
          "mov byte ptr [rdx], cl", "mov word ptr [rdx], cx", "mov dword ptr [rdx], ecx", "mov qword ptr [rdx], rcx")

_known = meaning.formal
_SHIFTS = {"rorx": "rorx {}, {}, 13", "shlx": "shlx {}, {}, {}", "shrx": "shrx {}, {}, {}", "sarx": "sarx {}, {}, {}", "bzhi": "bzhi {}, {}, {}"}


def lines(m):
    """[(what, a line of assembly)] over rcx, rdx, r8, r11 for a mnemonic that `meaning.formal` has no line for"""
    if m in ("popcnt", "tzcnt", "lzcnt", "blsr", "blsi"):
        return [(m, f"{m} rcx, r8"), (f"{m} of 32 bits", f"{m} ecx, r8d")]
    if m in _SHIFTS:
        return [(m, _SHIFTS[m].format("rcx", "r8", "rdx")), (f"{m} of 32 bits", _SHIFTS[m].format("ecx", "r8d", "edx"))]
    if m.startswith("cmov"):
        return [(m, f"cmp rcx, r8; {m} rdx, r8"), (f"{m} of 32 bits", f"cmp rcx, r8; {m} edx, ecx")]
    if m in ("adc", "sbb"):
        return [(m, f"cmp rcx, r8; {m} rdx, r8")]
    if m in ("inc", "dec", "not"):
        return [(m, f"{m} rcx"), (f"{m} of 32 bits", f"{m} ecx")]
    if m == "xchg":
        return [(m, "xchg rcx, r8")]
    if m in ("mul", "imul"):
        return [(m, f"{m} r8")]
    return []


def formal(mnemonics):
    """`meaning.formal`, and a line for those that it has none for. Jumps are left to the processor."""
    out = _known(mnemonics)
    if "movzx" in mnemonics:
        out["movzx of the second byte"] = "movzx edx, ch"
    for m in [m for m, line in out.items() if not line and m not in meaning.MEMORY_OR_CONTROL]:
        more = dict(lines(m))
        if more or m[0] == "j":
            del out[m]
            out |= more
    return out


SECOND = (iced.Register.AH, iced.Register.BH, iced.Register.CH, iced.Register.DH)


def second_byte(rule):
    """The rule of the executor for MOVZX, and AH, BH, CH, DH as its source: bits 8 to 15 of RAX, RBX, RCX, RDX"""
    def run(st, ins):
        if ins.op1_kind != iced.OpKind.REGISTER or ins.op1_register not in SECOND:
            return rule(st, ins)
        require(iced.RegisterExt.size(ins.op0_register) == 4, "a second byte goes to 32 bits")
        st.set_reg(ins.op0_register, X.widen(extract(15, 8, st.reg(iced.RegisterExt.full_register(ins.op1_register))), 24, False))
        return X._fall(ins)
    run.second_byte = True
    return run


def aligned(checker):
    """`meaning.checker`, which chooses an address that is a multiple of 32 for VMOVDQA alone. A row of a table is read with VMOVAPS."""
    @functools.wraps(checker)
    def run():
        mc = checker()
        if not hasattr(mc._needs_alignment, "aligned"):
            before = mc._needs_alignment
            mc._needs_alignment = lambda i: before(i) or i.mnemonic == iced.Mnemonic.VMOVAPS
            mc._needs_alignment.aligned = True
        return mc
    run.aligned = True
    return run


def install():
    """MOVZX from a second byte, addresses for VMOVAPS, and the lines above for `meaning.against_model`. Returns the mnemonics of `NEEDED` for which the
    executor has no formula of its own: none."""
    if not hasattr(meaning.checker, "aligned"):
        meaning.checker = aligned(meaning.checker)
    if not hasattr(X._EXEC[iced.Mnemonic.MOVZX], "second_byte"):
        X._EXEC[iced.Mnemonic.MOVZX] = second_byte(X._EXEC[iced.Mnemonic.MOVZX])
    meaning.formal = formal
    return {m for m in NEEDED if getattr(iced.Mnemonic, m.upper()) not in X._EXEC}


ADDED = install()


def shape(i, text):
    """`meaning.shape`, which does not know the name that iced-x86 prints for the lowest byte of r8 to r15"""
    return meaning.shape(i, re.sub(r"\b(r\d+)b\b", r"\1l", text))


def reached(code):
    """The instructions that control can get to, in order. What is behind them are tables."""
    F, out, todo = iced.FlowControl, {}, [0]
    while todo:
        at = todo.pop()
        while at not in out:
            require(0 <= at < len(code), "control leaves the machine code")
            i = iced.Decoder(64, code[at:at + 15], ip=at).decode()
            require(not i.is_invalid, f"no instruction at {at:#x}")
            out[at] = i
            if i.flow_control in (F.CONDITIONAL_BRANCH, F.UNCONDITIONAL_BRANCH):
                todo.append(i.near_branch_target)
            if i.flow_control in (F.UNCONDITIONAL_BRANCH, F.RETURN):
                break
            require(i.flow_control in (F.NEXT, F.CONDITIONAL_BRANCH), "control goes somewhere unknown")
            at = i.next_ip
    return [out[at] for at in sorted(out)]


def instructions(codes):
    """{text: encoding} of everything in some pieces of machine code, once for each shape"""
    show, out, seen, checker = iced.Formatter(iced.FormatterSyntax.INTEL), {}, set(), meaning.checker()
    for code in codes:
        for i in reached(code):
            text = show.format(i)
            key = shape(i, "" if i.mnemonic in meaning.STACK else text)
            if key not in seen:
                seen.add(key)
                checker.Model(i)  # raises if there is no formula
                out[text] = code[i.ip:i.ip + i.len]
    return out


@functools.lru_cache(None)
def encoded(line):
    from pare_x86_audit import isa_x86model_check
    return isa_x86model_check.encodings((line,))[0]


def against_cpu(codes=(), trials=60, seed=0):
    """All forms above and all instructions of these pieces of machine code, on random registers and memory: formulas and processor agree."""
    some = {**{x: encoded(x) for x in (*FORMS, *STORES)}, **instructions(codes)}
    return meaning.against_cpu(list(some.values()), trials, seed)


def against_model(mnemonics=(), part=(0, 1), count=2, seed=0, timeout=280):
    """As `meaning.against_model`: ({line: None or the complaint}, {line: was a wrong claim refused})"""
    return meaning.against_model(sorted({*NEEDED, *mnemonics}), part, count, seed, timeout)


# -- stores ---------------------------------------------------------------------------------------------------------------

MORE = """use X86.Machine.Prog.Exit.{raise}
use X86.Base.Address.{Bytes}
use X86.State.Segment
use X86.State.Segment.CodeSize.{code64}
use X86.State.Segment.SegmentKind.{codeSegment}
use X86.State.Translation.{Translation}
use X86.State.Translation.Translation.{ok}
"""
PLACES = """unfoldable pub places : Bytes → List Nat
places [] = []
places (x ∷ xs) = x.0 ∷ Bits.toNat x.1 ∷ places xs

"""
# 64-bit mode, addresses without tags, no alignment checks
MODE = """  cr0.pe = true; cr0.am = false; systemFlags.vm = false; efer.lma = true; efer.uaie = false; cr3.lamU57 = false; cr3.lamU48 = false;
  cr4.la57 = false; cr4.lass = false; cr4.lamSup = false; cs.kind = codeSegment code64 true false;
  cr0.em = false;"""


def _module(claims):
    """AnTT source: one claim for each (bytes of a store, state before, [address, byte, address, byte, ..])"""
    from pare_x86_audit import isa_x86model_check as formal_check

    def swap(text, old, new):
        require(text.count(old) == 1, f"the text for AnTT has changed: {old!r}")
        return text.replace(old, new)
    text = formal_check.HEAD.replace("SHOWN", "Bits.field (Table.get t.gpr rdx) 0 64").replace("ZMM", "false")
    text = swap(text, "\nunfoldable pub resolve0", MORE + "\nunfoldable pub resolve0")
    text = swap(text, "resolve0 (ask q k) = ask q λ x. resolve0 (k x)", "resolve0 (ask (Req.translate la _) k) = resolve0 (k (ok (Bits.toNat la)))\nresolve0 (ask q k) = ask q λ x. resolve0 (k x)")
    text = swap(text, "unfoldable pub then :", PLACES + "unfoldable pub then :")
    text = swap(text, "then k (ask _ _) = []", "then k (ask (Req.store _ bytes) j) = join (places bytes) (then k (j tt))\nthen k (ask _ _) = []")
    text = swap(text, "  cr0.em = false;", MODE)
    text = swap(text, "{ vendor = Vendor.intel }", "{ vendor = Vendor.intel; features = λ _. true }")  # with AVX, 16 bytes in one line are one store
    claim = swap(formal_check.CLAIM, "Unfold.all resolve0", "Unfold.all resolve0 places")
    features = ", ".join("Feature." + f for f in formal_check.FEATURES)
    for k, (raw, state, after) in enumerate(claims):
        gpr = f"Table.set (Table.set (r.gpr) rcx (0x{state['rcx']:x} # 64)) rdx (0x{state['rdx']:x} # 64)"
        vec = f"Table.set (r.vec) (1 # 5) (0x{state['ymm1']:x} # 512)"
        code = f"decodeBytes (baseline Mode.long64 [ {features} ]) [ {', '.join(f'0x{x:02X} # 8' for x in raw)} ]"
        text += claim.format(k=k, gpr=gpr, vec=vec, code=code, want=", ".join(f"0x{x:x}" for x in (*after, state["rdx"])))
    return text


def stores_against_model(stores=STORES, seed=0, timeout=280):
    """({line: None or the complaint}, {line: were a wrong byte and a byte too many refused}). The processor stores into a page full of other bytes;
    what has changed there is the claim."""
    from pare_x86_core import model_check
    from pare_x86_model_engine.antt_runner import run_antt_project
    cpu, rng, good, bad = model_check.Machine(), random.Random(f"stores:{seed}"), {}, {}
    try:
        for n, line in enumerate(stores):
            raw, state = encoded(line), model_check._random_state(rng)
            i = iced.Decoder(64, raw, ip=0).decode()
            size, at = iced.MemorySizeExt.size(i.memory_size), 1024 + 64 * rng.randrange(8)  # one cache line: a store across two may be two
            state |= {"rdx": cpu.data + at, "rsp": cpu.data + 64}
            for r in ("ymm1", "rcx"):  # no byte is the one that is there before
                state[r] = int.from_bytes(bytes(rng.randrange(1, 256) for _ in range(32 if r == "ymm1" else 8)), "little")
            cpu.install(raw)
            _, memory = cpu.run(state, bytes(4096))
            changed = [j for j, x in enumerate(memory) if x]
            require(changed == list(range(at, at + size)), f"{line}: the processor wrote elsewhere")
            after = [x for j in changed for x in (cpu.data + j, memory[j])]
            good[f"Store{n}"] = _module([(raw, state, after)])
            bad[f"Store{n}"] = _module([(raw, state, [*after[:-1], after[-1] ^ 1]), (raw, state, [*after, cpu.data + at + size, 0])])
    finally:
        cpu.close()
    ok = run_antt_project("PareStores", good, verify_core=True, jobs=1, timeout=timeout)
    control = run_antt_project("PareStoresControl", bad, verify_core=False, jobs=1, timeout=timeout)
    said = {x: (ok.errors or {}).get(f"Store{n}") or (None if ok.passed or ok.errors else "not checked: " + ok.antt_output[-600:]) for n, x in enumerate(stores)}
    return said, {x: "agrees0" in (control.errors or {}).get(f"Store{n}", "") for n, x in enumerate(stores)}


# -- the command ------------------------------------------------------------------------------------------------------------

def main(argv):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("survey", nargs="*"), a.add_argument("--no-model", action="store_true"), a.add_argument("--trials", type=int, default=60)
    a = a.parse_args(argv)
    machine.quiet()
    codes = []
    if a.survey:
        from pare_opt_x86_ext import dynout_proofs
        for folder in a.survey:
            for m in kernels.survey(Path(folder) / "dynout"):
                codes += dynout_proofs.compiled(m["blocks"]).values()
    mnemonics = {x.split()[0] for x in instructions(codes)}
    began, row = time.time(), against_cpu(codes, a.trials)
    print(f"processor: {row['runs']} runs of {row['instructions']} instructions, {len(row['mismatches'])} differ from the formulas, {time.time() - began:.0f} s", *row["mismatches"][:20], sep="\n  ", flush=True)
    ok = not row["mismatches"] and not ADDED
    if not a.no_model:
        for what, (said, refused) in (("lines", against_model(mnemonics)), ("stores", stores_against_model())):
            for k, why in said.items():
                if why or not refused[k]:
                    print(f"x86-model  {k}: {why or 'a wrong claim was not refused'}"[:900])
            print(f"x86-model agrees with the processor on {sum(v is None for v in said.values())} of {len(said)} {what} and refuses {sum(refused.values())} wrong claims, {time.time() - began:.0f} s", flush=True)
            ok &= all(v is None for v in said.values()) and all(refused.values())
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

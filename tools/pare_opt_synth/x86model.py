#!/usr/bin/env python3
"""The vector instructions of the kernels in Anthropic's x86-model, by AnTT.

    python3 -B tools/pare_opt_synth/x86model.py [--part I/N]

  laws     For every vector instruction that a body can have, one theorem about all contents of the registers: x86-model decodes the
           bytes of the instruction, executes them, and the target register holds `LAWS[name]`, lane by lane. Lane i of the
           result is a function of lane i of the operands because the right side is written that way (`zipLanes`, `mapLanes`).
  states   Every instruction on this processor, in eight states in which its first operand has every byte value once in some lane.
           The state after it is a claim that x86-model has to agree with. The formulas that the solvers get (`proofs.X`) are
           evaluated on the same states: processor, model and formulas agree on all 256 values of a lane. For two operands these are
           samples of the second one, not all pairs.

`antt-core` checks all accepted proofs again. Every law and every instruction has a wrong twin that has to be refused, otherwise the
check could not fail.
"""
import argparse
import ctypes
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

STATES = 8
CASES = {  # name -> (assembly, register that takes all 256 values)
    "vgf2p8affineqb": ("vgf2p8affineqb ymm0, ymm1, ymm2, 0x63", 1), "vgf2p8affineinvqb": ("vgf2p8affineinvqb ymm0, ymm1, ymm2, 0x63", 1),
    "vpshufb": ("vpshufb ymm0, ymm2, ymm1", 1), "vpaddb": ("vpaddb ymm0, ymm1, ymm2", 1), "vpsubb": ("vpsubb ymm0, ymm1, ymm2", 1), "vpaddusb": ("vpaddusb ymm0, ymm1, ymm2", 1),
    "vpsubusb": ("vpsubusb ymm0, ymm1, ymm2", 1), "vpand": ("vpand ymm0, ymm1, ymm2", 1), "vpor": ("vpor ymm0, ymm1, ymm2", 1), "vpxor": ("vpxor ymm0, ymm1, ymm2", 1),
    "vpminub": ("vpminub ymm0, ymm1, ymm2", 1), "vpmaxub": ("vpmaxub ymm0, ymm1, ymm2", 1), "vpcmpgtb": ("vpcmpgtb ymm0, ymm1, ymm2", 1), "vpcmpeqb": ("vpcmpeqb ymm0, ymm1, ymm2", 1),
    "vpsrlw + vpand": ("vpsrlw ymm0, ymm1, 4; vpand ymm0, ymm0, ymm2", 1), "vpmovmskb": ("vpmovmskb ecx, ymm1", 1), "vptest": ("vptest ymm1, ymm1; sete al", 1),
}

A, B = "(Bits.zext 256 a)", "(Bits.zext 256 (Bits.zext 256 b))"  # how the model reads a register operand, and one that could be memory
_below = "if Int.ofNat (Bits.toNat x) <ᵇ Int.ofNat (Bits.toNat y) then "


def _zip(w, f):
    return f"zipLanes {w} (λ x y. {f}) {A} {B}"


LAWS = {  # name -> (assembly, width of the lanes it writes, the result for ymm1 = a and ymm2 = b, a wrong result)
    "vpaddb": ("vpaddb ymm0, ymm1, ymm2", 8, _zip(8, "x + y"), _zip(8, "x - y")),
    "vpsubb": ("vpsubb ymm0, ymm1, ymm2", 8, _zip(8, "x - y"), _zip(8, "y - x")),
    "vpaddusb": ("vpaddusb ymm0, ymm1, ymm2", 8, _zip(8, "saturateUnsigned 8 (Int.ofNat (Bits.toNat x) + Int.ofNat (Bits.toNat y))"), _zip(8, "x + y")),
    "vpsubusb": ("vpsubusb ymm0, ymm1, ymm2", 8, _zip(8, "saturateUnsigned 8 (Int.ofNat (Bits.toNat x) - Int.ofNat (Bits.toNat y))"), _zip(8, "x - y")),
    "vpand": ("vpand ymm0, ymm1, ymm2", 64, _zip(64, "x &&& y"), _zip(64, "x ||| y")),
    "vpor": ("vpor ymm0, ymm1, ymm2", 64, _zip(64, "x ||| y"), _zip(64, "x ^^^ y")),
    "vpxor": ("vpxor ymm0, ymm1, ymm2", 64, _zip(64, "x ^^^ y"), _zip(64, "x &&& y")),
    "vpminub": ("vpminub ymm0, ymm1, ymm2", 8, _zip(8, _below + "x else y"), _zip(8, _below + "y else x")),
    "vpmaxub": ("vpmaxub ymm0, ymm1, ymm2", 8, _zip(8, _below + "y else x"), _zip(8, _below + "x else y")),
    "vpcmpgtb": ("vpcmpgtb ymm0, ymm1, ymm2", 8, _zip(8, "filled 8 (Bits.slt y x)"), _zip(8, "filled 8 (Bits.slt x y)")),
    "vpcmpeqb": ("vpcmpeqb ymm0, ymm1, ymm2", 8, _zip(8, "filled 8 (x == y)"), _zip(8, "filled 8 (Bits.slt y x)")),
    "vpshufb": ("vpshufb ymm0, ymm1, ymm2", 8, f"shuffleBytes {A} {B}", f"shuffleBytes {B} {A}"),
    "vgf2p8affineqb": ("vgf2p8affineqb ymm0, ymm1, ymm2, 0x63", 8, _zip(64, "mapLanes 8 (λ v. matrixTimes y v ^^^ (0x63 # 8)) x"), _zip(64, "mapLanes 8 (λ v. matrixTimes y v ^^^ (0x62 # 8)) x")),
    "vgf2p8affineinvqb": ("vgf2p8affineinvqb ymm0, ymm1, ymm2, 0x63", 8, _zip(64, "mapLanes 8 (λ v. matrixTimes y (Aes.inverse v) ^^^ (0x63 # 8)) x"),
                          _zip(64, "mapLanes 8 (λ v. matrixTimes y v ^^^ (0x63 # 8)) x")),
    "vpsrlw": ("vpsrlw ymm0, ymm1, 4", 16, "mapLanes 16 (λ x. x >>> 4) (Bits.zext 256 (Bits.zext 256 a))", "mapLanes 16 (λ x. x >>> 5) (Bits.zext 256 (Bits.zext 256 a))"),
}
_USE = """use X86.Base.Bits.{Bits}
use X86.Arith.Lanes.{mapLanes, saturateUnsigned, setLanes, zipLanes}
use X86.Arith.Packed.{filled}
use X86.Arith.Shuffle.{shuffleBytes}
use X86.Arith.Crypto.Aes
use X86.Arith.Crypto.Galois.{matrixTimes}
use X86.Base.Prelude.{compareInt, ◌<ᵇ◌}
use X86.Std.Int
use X86.Std.List
use X86.Init.{Int, addInt, divNat, mulNat, subBits, subInt, if◌then◌else◌, ◌-◌, ◌/◌, ◌==◌, ◌*◌, ◌&&&◌, ◌|||◌, ◌^^^◌, ◌>>>◌}
"""
_LAW = """
unfoldable pub value : Prog Regs → Option (Bits 512)
value (ret t) = some (Table.get t.vec (0 # 5))
value (exit _) = none
value (ask _ _) = none

unfoldable pub run : CpuModel → Regs → Option Instr → Option (Bits 512)
run c r none = none
run c r (some i) = value (one c r i 4)

-- A VEX instruction writes `v` into the low half of the register, in lanes of `w` bits, and zeros above.
unfoldable pub written : (w : Nat) (old : Bits 512) (v : Bits 256) → Bits 512
written w old v = Bits.splice old 0 (Bits.zext 256 (Bits.splice (0 # 512) 0 (Bits.zext 256
  (setLanes (Bits.zext 256 old) (List.map (λ i. (i, Bits.lane v w i)) (List.range (256 / w)))))))

unfoldable pub before : Regs → Bits 512 → Bits 512 → Regs
before r a b = record (start r) { vec = Table.set (Table.set r.vec (1 # 5) a) (2 # 5) b; }

pub law : (c : CpuModel) (r : Regs) (a b : Bits 512) →
  run c (before r a b) (decodeBytes (baseline Mode.long64 [ FEATURES ]) [ CODE ]) ≡ some (written WIDTH (Table.get r.vec (0 # 5)) (RESULT))
unfolding X86.Proofs.Unfold.all resolve0 one start value run written before
law c r a b = refl
"""


def laws(names):
    """({module: text}, the same with wrong results)"""
    from pare_x86_audit import isa_x86model_check as formal
    # `then` is a word of the operator if-then-else here
    head = re.sub(r"\bthen\b", "next", formal.HEAD).replace("SHOWN", "").replace("ZMM", "false").replace("[  ]", "[]").replace("use X86.State.Regs.Gpr", _USE + "use X86.State.Regs.Gpr")
    good, bad = {}, {}
    for name in names:
        asm, width, right, wrong = LAWS[name]
        text = head + _LAW.replace("FEATURES", ", ".join(f"Feature.{f}" for f in formal.FEATURES)).replace("CODE", ", ".join(f"0x{x:02X} # 8" for x in formal.encodings((asm,))[0])).replace("WIDTH", str(width))
        good[f"Law{list(LAWS).index(name)}"], bad[f"Law{list(LAWS).index(name)}"] = text.replace("RESULT", right), text.replace("RESULT", wrong)
    return good, bad


def states(name, rng, base):
    """Eight states: the first operand runs through all bytes, in a random order. The second is random, with special values mixed in."""
    from pare_x86_core import model_check
    order = bytes(rng.sample(range(256), 256))
    for k in range(STATES):
        state = {**model_check._random_state(rng), "rsp": base + 2048}
        part = order[32 * k:32 * k + 32]
        state["ymm1"] = int.from_bytes(part, "little")
        other = bytes(rng.choice((x, 0, 1, 0x7F, 0x80, 0xFF, rng.randrange(256), rng.randrange(256), rng.randrange(256))) for x in part)
        state["ymm2"] = int.from_bytes(b"\x0f" * 32 if "vpand" in name and "+" in name else other, "little")
        if name == "vptest" and k % 2:
            state["ymm1"] = 0
        yield state


def formulas(case, state):
    """The state after the instructions, by the formulas of `proofs.X`, as far as they define it."""
    import iced_x86 as iced
    from pare_opt_synth import proofs
    from pare_x86_audit import binary_check, isa_x86model_check as formal
    mc = binary_check.private("pare_x86_core.model_check")
    mc.X = proofs.X
    for raw in formal.encodings(tuple(case.asm)):
        want, _ = mc.Model(iced.Decoder(64, raw, ip=0).decode()).predict(state, bytes(4096), 0)
        state = {**state, **{n: v for n, (v, _) in want.items()}}
    return state


def modules(names):
    """({module: text}, the same with a wrong claim, {name: a disagreement between the solvers' formulas and the processor})"""
    from pare_x86_audit import isa_x86model_check as formal
    from pare_x86_core import model_check
    machine, good, bad, differs = model_check.Machine(), {}, {}, {}
    try:
        for name in names:
            i, (asm, _) = list(CASES).index(name), CASES[name]
            c = formal.Case(name, formal.SINGLE, [x.strip() for x in asm.split(";")], [], [])
            result = "rcx" if name == "vpmovmskb" else "rax" if name == "vptest" else "ymm0"
            claims = []
            for state in states(name, random.Random(name), machine.data):
                after = formal.trace(machine, c, state)
                mask = 255 if result == "rax" else -1
                if (formulas(c, state)[result] ^ after[-1][result]) & mask:
                    differs[name] = f"the formula differs from the processor for ymm1 = {state['ymm1']:#x}"
                claims.append((state, after))
            good[f"Case{i}"] = formal.module(c, claims)
            state, after = claims[0]
            bad[f"Case{i}"] = formal.module(c, [(state, after[:-1] + [{**after[-1], result: after[-1][result] ^ 1 << (0 if result == "rax" else 9)}])])
    finally:
        machine.close()
    return good, bad, differs


def _decide(project, names, prefix, table, good, bad, refused, timeout, differs):
    """{name: None or what is wrong}, {name: was the wrong twin refused for the right reason}, axioms, seconds"""
    from pare_x86_model_engine.antt_runner import run_antt_project
    ok = run_antt_project(project, good, verify_core=True, jobs=1, timeout=timeout)
    control = run_antt_project(project + "Control", bad, verify_core=False, jobs=1, timeout=timeout)
    claims, spoiled = {}, {}
    for n in names:
        i = f"{prefix}{list(table).index(n)}"
        claims[n] = differs.get(n) or ok.errors.get(i) or (None if ok.passed or ok.errors and ok.verdicts.get(i, (0, 1, 0))[1:] == (0, 0) else "not checked: " + ok.antt_output[-600:])
        spoiled[n] = refused in control.errors.get(i, "")
    return claims, spoiled, ok.axioms, ok.elapsed_check_s + ok.elapsed_core_s + control.elapsed_check_s


def check(part=(0, 1), timeout=1200):
    """{"laws" and "states": {name: None or what is wrong}, "spoiled": {(kind, name): was the wrong twin refused}}"""
    names = list(LAWS)[part[0]::part[1]]
    a = _decide("PareSynthLaws", names, "Law", LAWS, *laws(names), "TypeMismatch", timeout, {})
    names = list(CASES)[part[0]::part[1]]
    good, bad, differs = modules(names)
    b = _decide("PareSynthForms", names, "Case", CASES, good, bad, "agrees0", timeout, differs)
    return {"laws": a[0], "states": b[0], "spoiled": {**{("laws", n): x for n, x in a[1].items()}, **{("states", n): x for n, x in b[1].items()}}, "axioms": {"laws": a[2], "states": b[2]}, "seconds": round(a[3] + b[3], 1)}


def main(argv):
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--part", default="0/1")
    a = a.parse_args(argv)
    began, r = time.time(), check(tuple(map(int, a.part.split("/"))))
    for kind in ("laws", "states"):
        for n, why in r[kind].items():
            refused = r["spoiled"][kind, n]
            print(f"{'FAILED' if why or not refused else 'proved' if kind == 'laws' else 'agrees':7} {n:20} {'all registers' if kind == 'laws' else f'{STATES} states':14} wrong twin {'refused' if refused else 'NOT refused'} {(why or '')[:400]}")
    print(f"axioms: {r['axioms']}, {time.time() - began:.0f} s")
    return 0 if not any([*r["laws"].values(), *r["states"].values()]) and all(r["spoiled"].values()) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

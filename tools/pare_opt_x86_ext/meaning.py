#!/usr/bin/env python3
"""What the instructions of the blocks do. The proofs use formulas; here the formulas meet this processor, and this processor meets
Anthropic's x86-model.

    python3 -B tools/pare_opt_x86_ext/meaning.py [--no-model] [--no-cpu] survey ...

Every instruction that occurs in the blocks of the surveys runs with random registers and memory. x86-model gets one line for each
mnemonic: AnTT decodes the bytes, executes them and accepts by `refl` what the processor answered, or refuses. `antt-core` checks
again. A claim with one wrong bit has to be refused. These are tests on chosen numbers, no proofs.
"""
import argparse
import concurrent.futures
import random
import re
import struct
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import iced_x86 as iced  # noqa: E402
from pare_opt_x86_ext import kernels, machine, turns  # noqa: E402
from pare_opt_x86_ext.machine import M, X  # noqa: E402
from pare_x86_core import solver  # noqa: E402
from pare_x86_core.solver import require  # noqa: E402

JOBS = 2
STACK = {M.PUSH, M.POP}


def shape(i, text):
    """The text of an instruction with its registers numbered in the order in which they appear, and without displacements"""
    seen = {}

    def name(m):
        r = m.group(0)
        kind = r[0] if r[0] in "xy" else "b" if r[-1] in "lb" or r in ("ah", "bh", "ch", "dh") else "e" if r[0] == "e" or r[-1] == "d" else "w" if r[-1] == "w" or len(r) == 2 and r[0] != "r" else "r"
        full = r.lstrip("xy") if r[0] in "xy" else iced.RegisterExt.full_register(getattr(iced.Register, r.upper()))
        return f"{kind}{seen.setdefault(full, len(seen))}"
    text = re.sub(r"[+-]-?[0-9A-F]+h?(?=\])", "", re.sub(r"\b(r\d+)b\b", r"\1l", text))  # iced-x86 writes r8b for the lowest byte of r8, and Register has R8L
    return i.code, re.sub(r"\b(?:[xy]mm\d+|r\d+[dwbl]?|[re]?(?:ax|bx|cx|dx|si|di|bp|sp)|[abcd][lh]|(?:si|di|bp|sp)l)\b", name, text)


def instructions(surveys):
    """({text: encoding}, {text: why there is no formula}) of everything in the blocks of some surveys, once for each shape"""
    show, out, seen, without = iced.Formatter(iced.FormatterSyntax.INTEL), {}, set(), {}
    mc = checker()
    for folder in surveys:
        for m in kernels.survey(folder):
            if m["blocks"].exists():
                for code in machine.compiled(m["blocks"]).values():
                    for i in machine.decode(code):
                        text = show.format(i)
                        key = shape(i, "" if i.mnemonic in STACK else text)
                        if key in seen:
                            continue
                        seen.add(key)
                        try:
                            mc.Model(i)
                            out[text] = code[i.ip:i.ip + i.len]
                        except solver.Reject as why:
                            without[text] = str(why)
    return out, without


def checker():
    """`model_check` with the formulas of these proofs. An operation on floating-point numbers is a function without a meaning in the
    proofs; here it gets the one in `turns.OnNumbers`, element by element."""
    mc = machine.binary_check.private("pare_x86_core.model_check")
    mc.X = X
    vmovdqa = mc._needs_alignment
    mc._needs_alignment = lambda i: vmovdqa(i) or i.mnemonic == M.VMOVAPS  # both want an address that is a multiple of 32
    numbers = turns.OnNumbers()

    class Evaluator(solver.Evaluator):
        @staticmethod
        def _compile(node, children, slots):
            name = node.decl().name()
            if not name.startswith("ieee_"):
                return solver.Evaluator._compile(node, children, slots)
            op, w, sizes = name.split("_")[1], node.size(), [c.size() for c in children]
            if op == "fma":  # the first two in one, see `turns.OnZ3`
                return lambda a, *_: numbers.ieee(op, w, [(a[0] >> w, w), (a[0] & (1 << w) - 1, w), (a[1], w)])[0], [slots[c.get_id()] for c in children], w, sizes, ()
            return lambda a, *_: numbers.ieee(op, w, list(zip(a, sizes)))[0], [slots[c.get_id()] for c in children], w, sizes, ()
    mc.Evaluator = Evaluator
    mc.nans, last = 0, []

    class Model(mc.Model):
        def __init__(self, ins, *more):
            super().__init__(ins, *more)
            self.numbers = results(ins)

        def predict(self, *args):
            want, after = super().predict(*args)
            last[:] = [self.numbers, want]
            return want, after

    class Machine(mc.Machine):
        def run(self, *args):
            got, stored = super().run(*args)
            (name, w, count), want = last
            for at in (w * i for i in range(count)):
                x, y = (v >> at & (1 << w) - 1 for v in (want[name][0], got[name]))
                if x != y and is_nan(x, w) and is_nan(y, w):
                    got[name], mc.nans = got[name] ^ (x ^ y) << at, mc.nans + 1
            return got, stored
    mc.Model, mc.Machine = Model, Machine
    draw = mc._random_state
    mc._random_state = lambda rng: with_counts(with_numbers(draw(rng), rng), rng)
    return mc


def results(ins):
    """(register, width, how many) of the numbers that an instruction calculates; none for moves, comparisons, minimum and maximum"""
    m = re.match(r"V(?:(?:H?ADD|H?SUB|MUL|DIV|SQRT|FN?M(?:ADD|SUB)\d+)([PS])([SD])|CVT\w+2([PS])([SD]))$", X.MNEMONIC.get(ins.mnemonic, ""))
    if not m:
        return None, 0, 0
    many, size = (x for x in m.groups() if x)
    w = {"S": 32, "D": 64}[size]
    return f"ymm{iced.RegisterExt.number(ins.op0_register)}", w, X.op_bits(ins, 0) // w if many == "P" else 1


def is_nan(x, w):
    most = 0x7F800000 if w == 32 else 0x7FF << 52
    return x & (1 << w - 1) - 1 > most


def against_cpu(encodings, trials=60, seed=0):
    """Every one of these instructions on random registers and memory: the formulas and this processor have to agree. If both say that
    the result of a calculation is a NaN, it may be another NaN: LLVM leaves that open. `nans` counts how often."""
    mc = checker()
    return {**mc.check_instructions(encodings, trials, seed=seed), "nans": mc.nans}


def with_numbers(state, rng):
    """Now and then registers full of ordinary numbers, zeros, infinities and subnormals."""
    kind = rng.randrange(4)
    if kind:
        fmt, w = (("<f", 4), ("<d", 8))[kind % 2]
        some = [0.0, -0.0, 1.0, -1.5, float("inf"), float("-inf"), 1e-310 if w == 8 else 1e-40, 3.7e8, -2.0**31, 255.0, 0.1]
        for i in range(16):
            state[f"ymm{i}"] = int.from_bytes(b"".join(struct.pack(fmt, rng.choice(some) if rng.random() < 0.5 else rng.uniform(-1e6, 1e6)) for _ in range(32 // w)), "little")
    return state


COUNTS = (0, 1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 255, 0xFFFFFFFF, 1 << 32, 1 << 63)


def with_counts(state, rng):
    """Now and then registers full of numbers that a shift may meet: around the width of an element, and far above it."""
    for i in range(16):
        if rng.random() < 0.15:
            w = rng.choice((16, 32, 64))
            state[f"ymm{i}"] = sum((rng.choice(COUNTS) & (1 << w) - 1) << at for at in range(0, 256, w))
    return state


_SHIFTS = {"rorx": "rorx {}, {}, 13", "shlx": "shlx {}, {}, {}", "shrx": "shrx {}, {}, {}", "sarx": "sarx {}, {}, {}", "bzhi": "bzhi {}, {}, {}"}


def _general(m):
    """[(what, a line of assembly)] over rcx, rdx, r8 for instructions on general registers, of both sizes"""
    if m in ("popcnt", "tzcnt", "lzcnt", "blsr", "blsi"):
        return [(m, f"{m} rcx, r8"), (f"{m} of 32 bits", f"{m} ecx, r8d")]
    if m in _SHIFTS:
        return [(m, _SHIFTS[m].format("rcx", "r8", "rdx")), (f"{m} of 32 bits", _SHIFTS[m].format("ecx", "r8d", "edx"))]
    if m in ("adc", "sbb"):
        return [(m, f"cmp rcx, r8; {m} rdx, r8")]
    if m in ("inc", "dec"):
        return [(m, f"{m} rcx"), (f"{m} of 32 bits", f"{m} ecx")]
    return {"xchg": [(m, "xchg rcx, r8")], "mul": [(m, "mul r8")]}.get(m, [])


# Registers for x86-model: rax, rcx, rdx, r8 and all of ymm. In the blocks some of these read memory; what they do with the value is
# the same, and the reading itself is compared with the processor only.
def formal(mnemonics):
    """{mnemonic: a line of assembly}, one for each mnemonic that x86-model is asked about, by the kind of its operands, and one more for
    those that take an immediate or a register. Jumps are left to the processor."""
    out = {}
    three, two = "ymm1, ymm2, ymm3", "ymm1, ymm2"
    for m in sorted(mnemonics):
        if m in ("vpsllw", "vpsrlw", "vpsraw", "vpslld", "vpsrld", "vpsrad", "vpsllq", "vpsrlq"):
            line, out[f"{m} by a register"] = f"{m} ymm1, ymm2, 3", f"{m} ymm1, ymm2, xmm3"
        elif m in ("vpslldq", "vpsrldq", "vpshufd", "vpshuflw", "vpshufhw", "vpermq", "vpermilps", "vpermilpd", "vpermpd"):
            line = f"{m} ymm1, ymm2, 57"
            if m in ("vpermilps", "vpermilpd"):
                out[f"{m} by a register"] = f"{m} {three}"
        elif m in ("vpalignr", "vperm2i128", "vperm2f128", "vpblendw", "vpblendd", "vblendps", "vblendpd", "vshufps", "vshufpd", "vgf2p8affineqb", "vgf2p8affineinvqb"):
            line = f"{m} ymm1, ymm2, ymm3, 49"
        elif m in ("vsqrtps", "vsqrtpd", "vcvtdq2ps"):
            line = f"{m} {two}"
        elif m in ("vcvtdq2pd", "vcvtps2pd"):
            line = f"{m} ymm1, xmm2"
        elif m == "vcvtpd2ps":
            line = f"{m} xmm1, ymm2"
        elif m in ("vcmpps", "vcmppd"):
            line = f"{m} {three}, 1"
        elif m in ("vinserti128", "vinsertf128"):
            line = f"{m} ymm1, ymm2, xmm3, 1"
        elif m in ("vextracti128", "vextractf128"):
            line = f"{m} xmm1, ymm2, 1"
        elif m in ("vpblendvb", "vblendvps", "vblendvpd"):
            line = f"{m} ymm1, ymm2, ymm3, ymm4"
        elif m.startswith(("vpmovzx", "vpmovsx", "vpbroadcast", "vbroadcastss", "vbroadcastsd")):
            line = f"{m} ymm1, xmm2"
        elif m in ("vpabsb", "vpabsw", "vpabsd", "vmovdqa", "vmovdqu", "vmovaps", "vmovups", "vmovapd", "vmovupd", "vmovshdup", "vmovsldup", "vmovddup"):
            line = f"{m} {two}" if "mov" not in m or "dup" in m else None
        elif m in ("vpmovmskb", "vmovmskps", "vmovmskpd"):
            line = f"{m} eax, ymm1"
        elif m == "vinsertps":
            line = f"{m} xmm1, xmm2, xmm3, 0x98"
        elif m == "vextractps":
            line = f"{m} ecx, xmm1, 2"
        elif m == "vmovhlps":
            line = f"{m} xmm1, xmm2, xmm3"
        elif m == "vphminposuw":
            line = f"{m} xmm1, xmm2"
        elif m in ("vptest", "vtestps", "vtestpd"):
            line = f"{m} ymm1, ymm2; setne al"
        elif m in ("vmovd", "vmovq"):
            line = f"{m} xmm1, {'ecx' if m == 'vmovd' else 'rcx'}"
        elif m in ("vpinsrb", "vpinsrw", "vpinsrd", "vpinsrq"):
            line = f"{m} xmm1, xmm2, {'rcx' if m == 'vpinsrq' else 'ecx'}, 1"
        elif m in ("vpextrb", "vpextrw", "vpextrd", "vpextrq"):
            line = f"{m} {'rcx' if m == 'vpextrq' else 'ecx'}, xmm1, 1"
        elif m in MEMORY_OR_CONTROL:
            line = None
        elif m[0] == "v":
            line = f"{m} {three}"
        elif m in ("mov", "add", "sub", "and", "or", "xor", "imul", "test", "cmp"):
            line = {"test": "test ecx, ecx; sete al", "cmp": "cmp rcx, r8; setae al"}.get(m, f"{m} rcx, r8")
        elif m in ("shl", "shr", "sar", "rol", "ror"):
            line = f"{m} rcx, 3"
        elif m in ("shld", "shrd"):
            line = f"{m} rcx, r8, 13"
        elif m in ("movzx", "movsx"):
            line = f"{m} ecx, cl"
            if m == "movzx":
                out["movzx of the second byte"] = "movzx edx, ch"
        elif m.startswith("set"):
            line = f"cmp rcx, r8; {m} al"
        elif m == "lea":
            line = "lea rcx, [r8 + 32]"
        elif m in ("neg", "not"):
            line = f"{m} ecx"
        elif m.startswith("cmov"):
            line = f"cmp rcx, r8; {m} rcx, r8"
            out[f"{m} of 32 bits"] = f"cmp rcx, r8; {m} edx, ecx"
        elif more := _general(m):
            line = more[0][1]
            out |= dict(more)
        elif m[0] == "j":
            continue
        else:
            line = None
        out[m] = line
    return out


# What x86-model is not asked about: control flow, and moves between memory and registers. The processor is.
MEMORY_OR_CONTROL = {"ret", "nop", "push", "pop", "vzeroupper", "vmovdqa", "vmovdqu", "vmovaps", "vmovups", "vmovapd", "vmovupd", "vmovss", "vmovsd", "vbroadcasti128", "vbroadcastf128",
                     "vmovlps", "vmovlpd", "vmovhps", "vmovhpd", "vpmaskmovd", "vpmaskmovq", "vmaskmovps", "vmaskmovpd",
                     # `strided_isa.against_model` asks about these, with memory
                     "vpgatherdd", "vpgatherdq", "vpgatherqd", "vpgatherqq", "vgatherdps", "vgatherdpd", "vgatherqps", "vgatherqpd"}


def result(asm):
    """The register that the last of these instructions writes, by its name in a state"""
    from pare_x86_audit import isa_x86model_check as formal_check
    i = iced.Decoder(64, formal_check.encodings(tuple(asm))[-1], ip=0).decode()
    full = iced.RegisterExt.full_register(i.op0_register)
    return X.GPR_NAMES[iced.RegisterExt.number(full)] if iced.RegisterExt.is_gpr(full) else f"ymm{iced.RegisterExt.number(full)}"


def against_model(mnemonics, part=(0, 1), count=2, seed=0, timeout=280):
    """({line: None or the complaint}, {line: was a wrong claim refused})"""
    lines = formal(mnemonics)
    require(all(x or m in MEMORY_OR_CONTROL for m, x in lines.items()), f"no line for {[m for m, x in lines.items() if not x and m not in MEMORY_OR_CONTROL]}")
    return model_says([x for x in lines.values() if x][part[0]::part[1]], part[0], count, seed, timeout)


def model_says(lines, label, count=2, seed=0, timeout=280, aim=lambda state, line, k: state):
    """The same for any lines of assembly over the registers above. `aim` may change what state k of a line holds."""
    from pare_x86_audit import isa_x86model_check as formal_check
    from pare_x86_core import model_check
    from pare_x86_model_engine.antt_runner import run_antt_project
    cases = [formal_check.Case(x, formal_check.SINGLE, [y.strip() for y in x.split(";")], [], []) for x in lines]
    cpu, good, bad = model_check.Machine(), {}, {}
    try:
        for i, c in enumerate(cases):
            rng, claims = random.Random(f"{seed}:{c.spec}"), []
            for k in range(count):
                state = {**aim(with_counts(with_numbers(model_check._random_state(rng), rng), rng), c.spec, k), "rsp": cpu.data + 2048}
                claims.append((state, formal_check.trace(cpu, c, state)))
            good[f"Case{i}"] = formal_check.module(c, claims)
            state, after = claims[0]
            r = result(c.asm)
            bad[f"Case{i}"] = formal_check.module(c, [(state, after[:-1] + [{**after[-1], r: after[-1][r] ^ 1}])])
    finally:
        cpu.close()
    ok = run_antt_project(f"PareExtForms{label}", good, verify_core=True, jobs=1, timeout=timeout)
    control = run_antt_project(f"PareExtControl{label}", bad, verify_core=False, jobs=1, timeout=timeout)
    return ({c.spec: ok.errors.get(f"Case{i}") if ok.errors else (None if ok.passed else "not checked: " + ok.antt_output[-600:]) for i, c in enumerate(cases)},
            {c.spec: "agrees0" in control.errors.get(f"Case{i}", "") for i, c in enumerate(cases)})


def _one(job):
    machine.quiet()
    task, args = job
    return globals()[task](*args)


def main(argv):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("survey", nargs="+")
    a.add_argument("--no-model", action="store_true"), a.add_argument("--no-cpu", action="store_true")
    a.add_argument("--trials", type=int, default=60)
    a.add_argument("--workers", type=int, default=JOBS)
    a = a.parse_args(argv)
    machine.quiet()
    (forms, without), ok = instructions(a.survey), True
    mnemonics = sorted({f.split()[0] for f in forms})
    print(f"{len(forms)} forms of {len(mnemonics)} instructions; {len(without)} forms have no formula, no block with one of them is ever used: {sorted({x.split()[0] for x in without})}", flush=True)
    with concurrent.futures.ProcessPoolExecutor(min(a.workers, JOBS)) as pool:
        if not a.no_cpu:
            began, some = time.time(), list(forms.values())
            rows = list(pool.map(_one, [("against_cpu", (some[i::4], a.trials, i)) for i in range(4)]))
            wrong = [x for r in rows for x in r["mismatches"]]
            print(f"processor: {sum(r['runs'] for r in rows)} runs of {sum(r['instructions'] for r in rows)} instructions, {len(wrong)} differ from the formulas ({sum(r['nans'] for r in rows)} times another NaN), {time.time() - began:.0f} s", *wrong[:20], sep="\n  ", flush=True)
            ok &= not wrong
        if not a.no_model:
            began = time.time()
            rows = list(pool.map(_one, [("against_model", (mnemonics, (i, JOBS))) for i in range(JOBS)]))
            said, refused = ({k: v for r in rows for k, v in r[j].items()} for j in (0, 1))
            for k, why in said.items():
                if why or not refused[k]:
                    print(f"x86-model  {k}: {why or 'a wrong claim was not refused'}"[:600])
            print(f"x86-model agrees with the processor on {sum(v is None for v in said.values())} of {len(said)} lines and refuses {sum(refused.values())} wrong claims, {time.time() - began:.0f} s")
            ok &= all(v is None for v in said.values()) and all(refused.values())
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

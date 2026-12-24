#!/usr/bin/env python3
"""The vector instructions that `pare_opt_x86_ext/machine.py` gives a meaning to: shifts, GF(2^8), choices, comparisons, moves of
floating-point numbers, products, masked moves.

    python3 -B tools/test_pare_opt_x86_ext_isa.py [Class[.test] ...]

    Processor  every form, 128 and 256 bits, registers and memory, on at least 2000 states of this processor. All registers in full,
               flags and a page of memory are compared, so also what an instruction must not touch, and the upper half that it clears
    Model      every form with registers only, in Anthropic's x86-model; a claim with one wrong bit has to be refused
    Solvers    a second definition of each instruction, written down from the pseudocode of Intel's manual: Bitwuzla and Z3 have to
               agree that both are the same for all inputs, and both have to find an input for every definition that is a little wrong
    Blocks     loops that LLVM compiles to these instructions get their proofs, and do what rustc's own code does

The classes, and the tests of a class, do not depend on each other: run them side by side, each behind the gate for heavy jobs.
"""
import functools
import random
import re
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import iced_x86 as iced  # noqa: E402
import test_pare_opt_x86_ext as loops_test  # noqa: E402
import z3 as z  # noqa: E402
from pare_opt_x86_ext import machine, meaning, planner  # noqa: E402
from pare_opt_x86_ext.machine import M, OK, X, Z3  # noqa: E402
from pare_x86_core import elf, solver  # noqa: E402

TRIALS = 2000
BITS = {"xmm": 128, "ymm": 256}
SIZE = {32: "dword", 64: "qword", 128: "xmmword", 256: "ymmword"}


# -- the forms ----------------------------------------------------------------------------------------------------------------
# A line of assembly each. `#` stands for an immediate: this processor gets all 256 of them, the others a few.

def mem(bits):
    return f"{SIZE[bits]} ptr [rsi + 4*rdi + 24]"


def three(ops, more="", widths=("xmm", "ymm")):
    return [f"{op} {r}3, {r}1, {x}{more.replace('?', r)}" for op in ops.split() for r in widths for x in (f"{r}2", mem(BITS[r]))]


def two(ops, more="", widths=("xmm", "ymm")):
    return [f"{op} {r}3, {x}{more}" for op in ops.split() for r in widths for x in (f"{r}2", mem(BITS[r]))]


COUNTED = "psllw pslld psllq psrlw psrld psrlq psraw psrad"
FORMS = {
    "shift_each": three("vpsllvd vpsrlvd vpsravd vpsllvq vpsrlvq"),
    "shift_all": [f"v{op} {r}3, {r}1, {x}" for op in COUNTED.split() for r in BITS for x in ("xmm2", mem(128), "#")] + [f"v{op} ymm3, ymm1, xmm1" for op in COUNTED.split()]
                 + [f"{op} xmm3, {x}" for op in COUNTED.split() for x in ("xmm2", mem(128))],
    "field": three("vgf2p8mulb") + ["vgf2p8mulb ymm3, ymm1, ymm1"] + three("vgf2p8affineqb", ", #"),
    "choices": three("vpblendvb vblendvps vblendvpd", ", ?9") + three("vpblendw vpblendd vblendps vblendpd", ", #"),
    "equal": three("vpcmpeqb vpcmpeqw vpcmpeqd vpcmpeqq vpcmpgtb vpcmpgtw vpcmpgtd vpcmpgtq") + [f"{op} ecx, {r}1" for op in ("vpmovmskb", "vmovmskps", "vmovmskpd") for r in BITS],
    "extreme": three("vpminub vpmaxub vpminsb vpmaxsb vpminuw vpmaxuw vpminsw vpmaxsw vpminud vpmaxud vpminsd vpmaxsd"),
    "insert": ["vinsertps xmm3, xmm1, xmm2, #", f"vinsertps xmm3, xmm1, {mem(32)}, #", "vinsertps xmm3, xmm1, xmm1, #", "vextractps ecx, xmm1, #", f"vextractps {mem(32)}, xmm1, #"],
    "shuffle": three("vshufps vshufpd", ", #") + two("vpermilps vpermilpd", ", #"),
    "places": three("vunpcklps vunpckhps vunpcklpd vunpckhpd vpermilps vpermilpd") + ["vmovsd xmm3, xmm1, xmm2", f"vmovsd xmm3, {mem(64)}", f"vmovsd {mem(64)}, xmm1", "vmovhlps xmm3, xmm1, xmm2",
              "vmovddup xmm3, xmm2", f"vmovddup xmm3, {mem(64)}", "vmovddup ymm3, ymm2", f"vmovddup ymm3, {mem(256)}"]
              + [x for op in ("vmovlps", "vmovlpd", "vmovhps", "vmovhpd") for x in (f"{op} xmm3, xmm1, {mem(64)}", f"{op} {mem(64)}, xmm1")],
    "products": three("vpmulhw vpmulhuw vpmulhrsw vpmaddubsw vpmaddwd vpsignb vpsignw vpsignd") + two("vpabsb vpabsw vpabsd"),
    "masked": [x for op in ("vpmaskmovd", "vpmaskmovq", "vmaskmovps", "vmaskmovpd") for r in BITS for x in (f"{op} {r}3, {r}1, {mem(BITS[r])}", f"{op} {mem(BITS[r])}, {r}1, {r}2")],
    "neighbours": three("vhaddps vhsubps vhaddpd vhsubpd"),
    "fused": three(" ".join(f"vf{k}{o}p{p}" for k in ("msub", "nmadd", "nmsub") for o in ("132", "213", "231") for p in "sd")),
}
SOME = {"vinsertps": (0x00, 0x1E, 0x98, 0xE4, 0x4F), "vextractps": (0, 2, 7)}  # immediates for the solvers and x86-model


def mnemonic(line):
    return line.split()[0]


def lines_of(line, immediates=None):
    return [line.replace("#", str(k)) for k in immediates or SOME.get(mnemonic(line), (0x1B, 0xC6, 0x35))] if "#" in line else [line]


@functools.lru_cache(None)
def encodings(lines, ip=0):
    """The instruction behind each line"""
    code, _ = elf.assemble("forms", "\n".join(lines))
    raw = [code[i.ip:i.ip + i.len] for i in iced.Decoder(64, code, ip=0)]
    assert len(raw) == len(lines), "one instruction for each line"
    return [(r, iced.Decoder(64, r, ip=ip).decode()) for r in raw]


# -- this processor -------------------------------------------------------------------------------------------------------------

class Processor(unittest.TestCase):
    def forms(self, group, trials=TRIALS):
        mc, rng = meaning.checker(), random.Random(group)
        cpu, runs, once = mc.Machine(), 0, []
        try:
            for form in FORMS[group]:
                # The immediate of vgf2p8affineqb is only added, and its formula is large. All others choose something by it.
                some = tuple(lines_of(form, (0, *(1 << i for i in range(8)), 0xFF, 0x63, 0x1B, 0x5A, 0xA5, 0x0F, 0xF0) if mnemonic(form) == "vgf2p8affineqb" else range(256)))
                each = -(-trials // len(some))
                for at_line, (line, (raw, ins)) in enumerate(zip(some, encodings(some, cpu.ip))):
                    cpu.install(raw)
                    formulas, last = mc.Model(ins), ins.op_count - 1
                    counts = meaning.COUNTS if group.startswith("shift") and "#" not in form else ()
                    for t in range(each + len(counts) + 2 * (at_line % 32 == 0)):
                        state = mc._random_state(rng)
                        mc._aim(ins, state, rng, cpu.data)
                        operand = state[f"ymm{rng.randrange(16)}"] if rng.random() < 0.7 else rng.getrandbits(256)
                        if t < len(counts):  # every one of these numbers, as the count of all lanes. What is above a common count means nothing
                            w = 32 if mnemonic(form)[-2:] == "vd" else 64
                            low = sum((counts[t] & (1 << w) - 1) << at for at in range(0, 64, w))
                            operand = low * (1 + (1 << 64) + (1 << 128) + (1 << 192)) if group == "shift_each" else low | rng.getrandbits(64) << 64
                            if ins.op_kind(last) == OK.REGISTER:
                                state[f"ymm{iced.RegisterExt.number(ins.op_register(last))}"] = operand
                        memory = bytearray(rng.randbytes(4096))
                        for at in formulas.addresses.run(state)[:1]:
                            n = X.mem_bytes(ins)
                            memory[at - cpu.data:at - cpu.data + n] = operand.to_bytes(32, "little")[:n]
                        # Twice with registers that are constants for the formulas: some of them are built in another way then.
                        with_state = mc.Model(ins, state) if t >= each + len(counts) else formulas

                        def differ():
                            want, after = with_state.predict(state, bytes(memory), cpu.data)
                            got, stored = cpu.run(state, bytes(memory))
                            return [n for n, (v, k) in want.items() if (got[n] ^ v) & k] + ["memory"] * (stored != after)
                        runs += 1
                        wrong = differ()
                        if wrong:  # one core of this machine is known to be faulty: a real difference comes back every time
                            again = [differ() for _ in range(3)]
                            self.assertFalse(all(again), (line, wrong, {k: hex(v) for k, v in state.items() if k[:3] == "ymm"}))
                            once.append((line, wrong))
                self.assertGreaterEqual(len(some) * each, trials)
        finally:
            cpu.close()
        print(f"\n  {group}: {len(FORMS[group])} forms, {runs:,} runs, all as the formulas say" + (f"; differed once and never again, so not by the formulas: {once}" if once else ""), flush=True)
        self.assertLess(len(once), 5)

    def test_a_wrong_formula_is_noticed(self):
        """The control for all of this: with one bit of the result turned over in every formula, no form agrees with the processor."""
        def spoiled(run):
            def wrong(st, ins):
                out, r = run(st, ins), ins.op0_register
                if st.env.stores:
                    *where, value = st.env.stores[-1]
                    st.env.stores[-1] = (*where, value ^ 1)
                elif iced.RegisterExt.is_vector_register(r):
                    st.vec[iced.RegisterExt.number(r)] = st.vec[iced.RegisterExt.number(r)] ^ 1
                else:
                    st.gpr[X.gpr_number(r)] = st.gpr[X.gpr_number(r)] ^ 1
                return out
            return wrong
        some = encodings(tuple(lines_of(f)[0] for forms in FORMS.values() for f in forms))
        real = dict(X._EXEC)
        X._EXEC.update({ins.mnemonic: spoiled(real[ins.mnemonic]) for _, ins in some})
        try:
            r = meaning.checker().check_instructions([raw for raw, _ in some], 10)
        finally:
            X._EXEC.clear()
            X._EXEC.update(real)
        self.assertEqual(r["instructions"], len({raw for raw, _ in some}))
        self.assertEqual(len(r["mismatches"]), r["instructions"], "a wrong formula agrees with the processor")
        print(f"\n  {r['instructions']} forms with one wrong bit in the formula: all are noticed", flush=True)

    def test_every_pair_of_bytes(self):
        """GF(2^8) has 65536 products. Here are all of them, on both sides."""
        mc = meaning.checker()
        cpu = mc.Machine()
        try:
            (raw, ins), = encodings(("vgf2p8mulb ymm3, ymm1, ymm2",), cpu.ip)
            cpu.install(raw)
            formulas, state = mc.Model(ins), {**mc._random_state(random.Random(0)), "rsp": cpu.data + 2048}
            seen = set()
            for x in range(256):
                for y in range(0, 256, 32):
                    state["ymm1"], state["ymm2"] = int.from_bytes(bytes([x] * 32), "little"), int.from_bytes(bytes(range(y, y + 32)), "little")
                    want, _ = formulas.predict(state, bytes(4096), cpu.data)
                    got, _ = cpu.run(state, bytes(4096))
                    self.assertEqual(got["ymm3"], want["ymm3"][0], (x, y))
                    seen |= {(x, y + i) for i in range(32)}
            self.assertEqual(len(seen), 65536)
        finally:
            cpu.close()


def _by_group(cls, run):
    for group in FORMS:
        setattr(cls, f"test_{group}", functools.partialmethod(run, group))


_by_group(Processor, Processor.forms)


# -- x86-model --------------------------------------------------------------------------------------------------------------------

def aimed(state, line, k):
    """Counts that matter, for the shifts by a register: random ones are nearly always too large."""
    m = re.fullmatch(r"v?ps[lr][la]v?[wdq] .*xmm(\d+)|vps[lr][la]v([dq]) .*ymm(\d+)", line)
    if m:
        w = {"d": 32, "q": 64}.get(line.split()[0][-1], 64) if "v" in line.split()[0][1:] else 64
        some = meaning.COUNTS[k::3] if w == 64 else (3, 31, 32, 255)
        state[f"ymm{m[1] or m[3]}"] = sum((some[(k + i) % len(some)] & (1 << w) - 1) << w * i for i in range(256 // w))
    return state


class Model(unittest.TestCase):
    def forms(self, group):
        """The template of the claims knows registers only. What an instruction does with a value from memory is the same, and that
        it reads the right bytes is compared with the processor."""
        lines = [x for form in FORMS[group] if "ptr" not in form for x in lines_of(form)]
        if not lines:
            self.skipTest("only forms with memory, which these claims cannot express; the processor has them")
        said, refused = meaning.model_says(lines, "Isa" + group.title().replace("_", ""), count=4, timeout=550, aim=aimed)
        self.assertEqual({k: v for k, v in said.items() if v}, {})
        self.assertEqual([k for k, yes in refused.items() if not yes], [], "a claim with a wrong bit was accepted")
        print(f"\n  {group}: x86-model agrees on {len(said)} lines, 4 states each, and refuses {sum(refused.values())} wrong claims", flush=True)


_by_group(Model, Model.forms)


# -- the manual -------------------------------------------------------------------------------------------------------------------
# o[0] is the destination as it was, then come the sources; a legacy form has its first source in o[0]. Immediates are numbers.

def cut(v, w):
    return [solver.extract(i + w - 1, i, v) for i in range(0, v.size(), w)]


def glue(parts):
    return parts[0] if len(parts) == 1 else z.Concat(*reversed(parts))


def on(w, f):
    return lambda o: glue([f(x, y) for x, y in zip(cut(o[-2], w), cut(o[-1], w))])


def alone(w, f):
    return lambda o: glue([f(x) for x in cut(o[-1], w)])


def in_lanes(f):
    """f(lane of the first source, lane of the second, number of the lane) gives the elements of one lane of 128 bits"""
    return lambda o: glue([e for i, (x, y) in enumerate(zip(cut(o[1], 128), cut(o[2], 128))) for e in f(x, y, i, o)])


def number(v, w):
    return z.BitVecVal(v, w)


def top(x):
    return z.Extract(x.size() - 1, x.size() - 1, x) == 1


def common(w, kind, most=None, count=lambda n: number(n, 64) if isinstance(n, int) else z.Extract(63, 0, n)):
    """IF COUNT > w - 1 THEN zeros, or COUNT = w - 1 for the arithmetic one"""
    def run(o):
        n = count(o[-1])
        far, k = z.UGT(n, w - 1 if most is None else most), z.Extract(w - 1, 0, n)
        return glue([{"sll": z.If(far, number(0, w), x << k), "srl": z.If(far, number(0, w), z.LShR(x, k)), "sra": z.If(far, x >> number(w - 1, w), x >> k)}[kind] for x in cut(o[-2], w)])
    return run


def clmul(poly):
    """tword is the product without carries; IF tword.bit[i] THEN tword ^= poly << (i - 8), for i from 14 to 8"""
    def run(x, y):
        t = number(0, 16)
        for i in range(8):
            t = t ^ z.If(z.Extract(i, i, y) == 1, z.ZeroExt(8, x) << i, number(0, 16))
        for i in range(14, 7, -1):
            t = t ^ z.If(z.Extract(i, i, t) == 1, number(poly << i - 8, 16), number(0, 16))
        return z.Extract(7, 0, t)
    return run


def affine(row=lambda i: 7 - i):
    """retbyte.bit[i] = parity(qword.byte[7 - i] AND byte) XOR imm8.bit[i]"""
    def run(o):
        out = []
        for q, matrix in zip(cut(o[1], 64), cut(o[2], 64)):
            for byte in cut(q, 8):
                for i in range(8):
                    bit = number(o[3] >> i & 1, 1)
                    for b in cut(cut(matrix, 8)[row(i)] & byte, 1):
                        bit = bit ^ b
                    out.append(bit)
        return glue(out)
    return run


def by_mask(w, chosen=lambda m: top(m)):
    return lambda o: glue([z.If(chosen(m), y, x) for x, y, m in zip(*(cut(v, w) for v in o[1:4]))])


def by_number(w, each=8):
    return lambda o: glue([y if o[3] >> i % each & 1 else x for i, (x, y) in enumerate(zip(cut(o[1], w), cut(o[2], w)))])


def signs(w):
    return lambda o: z.ZeroExt(64 - o[1].size() // w, glue([z.Extract(w - 1, w - 1, x) for x in cut(o[1], w)]))


def insert(o, clear_first=False, memory_has_lanes=False):
    """COUNT_S = imm8[7:6] for a register, COUNT_D = imm8[5:4], ZMASK = imm8[3:0]"""
    k, zero = o[3], number(0, 32)
    value = o[2] if o[2].size() == 32 else cut(o[2], 32)[k >> 6]
    if memory_has_lanes and o[2].size() == 32:
        value = value if k >> 6 == 0 else zero
    out = cut(o[1], 32)
    if clear_first:
        out = [zero if k >> i & 1 else x for i, x in enumerate(out)]
    out[k >> 4 & 3] = value
    return glue(out if clear_first else [zero if k >> i & 1 else x for i, x in enumerate(out)])


def pick(v, w, i):
    return cut(v, w)[i]


def order_of(w, bit):
    """vpermilps and vpermilpd: by an immediate, or by bits of each element of the second source"""
    def run(o):
        source, out = o[1], []
        for i in range(source.size() // w):
            lane = cut(cut(source, 128)[i * w // 128], w)
            if isinstance(o[2], int):
                out.append(lane[o[2] >> 2 * (i % 4) & 3 if w == 32 else o[2] >> i & 1])
            else:
                c = cut(o[2], w)[i]
                got = lane[0]
                for k in range(1, len(lane)):
                    got = z.If((z.Extract(1, 0, c) if w == 32 else z.Extract(bit, bit, c)) == k, lane[k], got)
                out.append(got)
        return glue(out)
    return run


def saturated(x, low, most, w):
    return z.Extract(w - 1, 0, z.If(x > most, number(most, x.size()), z.If(x < low, number(low, x.size()), x)))


def byte_products(first=z.ZeroExt, second=z.SignExt):
    def one(x, y):
        p = [first(24, a) * second(24, b) for a, b in zip(cut(x, 8), cut(y, 8))]
        return saturated(p[1] + p[0], -32768, 32767, 16)
    return on(16, one)


def word_products(x, y):
    p = [z.SignExt(16, a) * z.SignExt(16, b) for a, b in zip(cut(x, 16), cut(y, 16))]
    return p[0] + p[1]


def rounded(x, y, half=1):
    """temp = ((SRC1 * SRC2) >> 14) + 1; DEST = temp[16:1]"""
    return z.Extract(16, 1, (z.SignExt(16, x) * z.SignExt(16, y) >> 14) + half)


def signed_by(x, y):
    return z.If(y < 0, -x, z.If(y == 0, number(0, x.size()), x))


def masked(w, others=None):
    """A load: o is (old, mask, memory). A store: (memory, mask, value), and what the mask leaves out stays."""
    def run(o, store):
        rest = others or ((lambda m, x: m) if store else (lambda m, x: number(0, w)))
        return glue([z.If(top(m), x, rest(q, x)) for q, m, x in zip(*(cut(v, w) for v in o))])
    return run


def two_of(name, w):
    return in_lanes(lambda x, y, i, o: [Z3.ieee(name, w, cut(v, w)[k:k + 2]) for v in (x, y) for k in range(0, 128 // w, 2)])


def fused(order, w, product, addend):
    flip = lambda x, yes: x ^ number(1 << w - 1, w) if yes else x  # noqa: E731
    return lambda o: glue([Z3.ieee("fma", w, [flip(e[int(order[0]) - 1], product), e[int(order[1]) - 1], flip(e[int(order[2]) - 1], addend)]) for e in zip(*(cut(v, w) for v in o[:3]))])


MANUAL = {
    "vgf2p8mulb": on(8, clmul(0x11B)), "vgf2p8affineqb": affine(), "vpblendvb": by_mask(8), "vblendvps": by_mask(32), "vblendvpd": by_mask(64),
    "vpblendw": by_number(16), "vpblendd": by_number(32), "vblendps": by_number(32), "vblendpd": by_number(64), "vpmovmskb": signs(8), "vmovmskps": signs(32), "vmovmskpd": signs(64),
    "vinsertps": insert, "vextractps": lambda o: pick(o[1], 32, o[2] & 3), "vpermilps": order_of(32, 0), "vpermilpd": order_of(64, 1),
    "vshufps": in_lanes(lambda x, y, i, o: [pick(v, 32, o[3] >> s & 3) for v, s in ((x, 0), (x, 2), (y, 4), (y, 6))]),
    "vshufpd": in_lanes(lambda x, y, i, o: [pick(v, 64, o[3] >> 2 * i + s & 1) for v, s in ((x, 0), (y, 1))]),
    "vunpcklps": in_lanes(lambda x, y, i, o: [pick(v, 32, k) for k in (0, 1) for v in (x, y)]), "vunpckhps": in_lanes(lambda x, y, i, o: [pick(v, 32, k) for k in (2, 3) for v in (x, y)]),
    "vunpcklpd": in_lanes(lambda x, y, i, o: [pick(v, 64, 0) for v in (x, y)]), "vunpckhpd": in_lanes(lambda x, y, i, o: [pick(v, 64, 1) for v in (x, y)]),
    "vmovhlps": lambda o: glue([pick(o[2], 64, 1), pick(o[1], 64, 1)]), "vmovddup": lambda o: glue([pick(v, 64, 0) for v in (cut(o[1], 128) if o[1].size() > 64 else [o[1]]) for _ in "ab"]),
    "vpmulhw": on(16, lambda x, y: z.Extract(31, 16, z.SignExt(16, x) * z.SignExt(16, y))), "vpmulhuw": on(16, lambda x, y: z.Extract(31, 16, z.ZeroExt(16, x) * z.ZeroExt(16, y))),
    "vpmulhrsw": on(16, rounded), "vpmaddubsw": byte_products(), "vpmaddwd": on(32, word_products),
}
for _w, _n in ((8, "b"), (16, "w"), (32, "d"), (64, "q")):
    ones, none = number(-1, _w), number(0, _w)
    MANUAL["vpcmpeq" + _n] = on(_w, lambda x, y, a=ones, b=none: z.If(x == y, a, b))
    MANUAL["vpcmpgt" + _n] = on(_w, lambda x, y, a=ones, b=none: z.If(x > y, a, b))
    if _w < 64:
        MANUAL["vpabs" + _n], MANUAL["vpsign" + _n] = alone(_w, lambda x: z.If(x < 0, -x, x)), on(_w, signed_by)
        MANUAL.update({f"vpmins{_n}": on(_w, lambda x, y: z.If(x < y, x, y)), f"vpmaxs{_n}": on(_w, lambda x, y: z.If(x > y, x, y)),
                       f"vpminu{_n}": on(_w, lambda x, y: z.If(z.ULT(x, y), x, y)), f"vpmaxu{_n}": on(_w, lambda x, y: z.If(z.UGT(x, y), x, y))})
    if _w > 8:
        for _k in ("sll", "srl", "sra")[:2 if _w == 64 else 3]:
            MANUAL[f"p{_k}{_n}"] = MANUAL[f"vp{_k}{_n}"] = common(_w, _k)
    if _w > 16:
        MANUAL["vpsllv" + _n] = on(_w, lambda x, y, w=_w: z.If(z.ULT(y, w), x << y, number(0, w)))
        MANUAL["vpsrlv" + _n] = on(_w, lambda x, y, w=_w: z.If(z.ULT(y, w), z.LShR(x, y), number(0, w)))
        MANUAL["vpsravd"] = on(32, lambda x, y: z.If(z.ULT(y, 32), x >> y, z.If(x < 0, number(-1, 32), number(0, 32))))
        for _m in ({32: ("vpmaskmovd", "vmaskmovps"), 64: ("vpmaskmovq", "vmaskmovpd")}[_w]):
            MANUAL[_m] = masked(_w)
        _p = {32: "s", 64: "d"}[_w]
        MANUAL["vhaddp" + _p], MANUAL["vhsubp" + _p] = two_of("fadd", _w), two_of("fsub", _w)
        for _k, _signs in (("msub", (False, True)), ("nmadd", (True, False)), ("nmsub", (True, True))):
            for _o in ("132", "213", "231"):
                MANUAL[f"vf{_k}{_o}p{_p}"] = fused(_o, _w, *_signs)


def executed(line):
    """What the formulas of `machine.py` say: (instruction, the 256 or 64 bits of the register after it, or what is stored)"""
    from pare_x86_core import model_check
    (raw, ins), = encodings((line,))
    env = model_check.RecordingEnv()
    st = X.State.symbolic("", env)
    X.execute(st, ins)
    if env.stores:
        return ins, env.stores[0][3]
    r, number_ = ins.op0_register, iced.RegisterExt.number
    return ins, st.vec[number_(r)] if iced.RegisterExt.is_vector_register(r) else st.gpr[X.gpr_number(r)]


def expected(ins, how):
    """The same from a definition of the manual's kind, with the names that `executed` uses for registers and memory"""
    o = []
    for i in range(ins.op_count):
        kind = ins.op_kind(i)
        if kind == OK.MEMORY:
            o.append(z.BitVec("load0", 8 * X.mem_bytes(ins)))
        elif kind == OK.REGISTER and iced.RegisterExt.is_vector_register(ins.op_register(i)):
            v = z.BitVec(f"ymm{iced.RegisterExt.number(ins.op_register(i))}", 256)
            o.append(v if X.op_bits(ins, i) == 256 else z.Extract(127, 0, v))
        else:
            o.append(ins.immediate(i) & 255 if kind == OK.IMMEDIATE8 else None)
    to_memory, name = ins.op0_kind == OK.MEMORY, X.MNEMONIC[ins.mnemonic].lower()
    if name == "vmovsd":
        out = z.Extract(63, 0, o[1]) if to_memory else z.ZeroExt(64, o[1]) if len(o) == 2 else glue([z.Extract(63, 0, o[2]), z.Extract(127, 64, o[1])])
    elif re.fullmatch("vmov[lh]p[sd]", name):
        high = name[4] == "h"
        out = pick(o[1], 64, high) if to_memory else glue([pick(o[1], 64, 0), o[2]] if high else [o[2], pick(o[1], 64, 1)])
    else:
        out = how(o, to_memory) if "maskmov" in name else how(o)
    if to_memory:
        return out
    if not iced.RegisterExt.is_vector_register(ins.op0_register):
        return out if out.size() == 64 else z.ZeroExt(64 - out.size(), out)
    if out.size() == 256:
        return out
    return z.Concat(number(0, 128) if ins.encoding == iced.EncodingKind.VEX else z.Extract(255, 128, z.BitVec("ymm3", 256)), out)


def anywhere(question):
    """The same question about any numbers: every part of a register or of memory gets a name, in the order in which it is met; parts that
    overlap are one. Then the lanes of a vector are one question, and what is proved is never less than what was asked."""
    used = [(x, *x.decl().params(), str(args[0])) for x, kind, args in solver.subterms(question) if kind == z.Z3_OP_EXTRACT and args[0].decl().kind() == z.Z3_OP_UNINTERPRETED and not args[0].children()]
    whole = []  # [register, highest bit, lowest bit], apart from each other
    for _, hi, lo, r in used:
        touching = [w for w in whole if w[0] == r and lo <= w[1] and w[2] <= hi]
        merged = [r, max([hi, *(w[1] for w in touching)]), min([lo, *(w[2] for w in touching)])]
        at = whole.index(touching[0]) if touching else len(whole)
        whole = [merged if i == at else w for i, w in enumerate([*whole, None][:max(len(whole), at + 1)]) if i == at or w not in touching]

    def named(hi, lo, r):
        i, (_, top_, low) = next((i, w) for i, w in enumerate(whole) if w[0] == r and w[2] <= lo and hi <= w[1])
        return solver.extract(hi - low, lo - low, z.BitVec(f"part{i}", top_ - low + 1))
    return z.substitute(question, *[(x, named(hi, lo, r)) for x, hi, lo, r in used]) if used else question


def pieces(name, got, want, size=32):
    return [(f"{name} [{at}]", anywhere(solver.extract(at + size - 1, at, got) != solver.extract(at + size - 1, at, want))) for at in range(0, got.size(), size)]


# (what is wrong, line, a definition that somebody could have written). The solvers have to tell each from the instruction.
WRONG = [
    ("the count is taken modulo the width, as for shl", "vpsllw ymm3, ymm1, xmm2", common(16, "sll", 65535, lambda n: z.Extract(63, 0, n) & 15)),
    ("the count is 32 bits long", "vpslld ymm3, ymm1, xmm2", common(32, "sll", None, lambda n: z.ZeroExt(32, z.Extract(31, 0, n)))),
    ("the count is 32 bits long", "vpsrad xmm3, xmm1, xmm2", common(32, "sra", None, lambda n: z.ZeroExt(32, z.Extract(31, 0, n)))),
    ("the count is in the upper half", "vpsrlq ymm3, ymm1, xmm2", common(64, "srl", None, lambda n: z.Extract(127, 64, n))),
    ("one bit less is the most", "vpsrlw xmm3, xmm1, xmm2", common(16, "srl", 14)),
    ("the sign is lost", "vpsraw ymm3, ymm1, xmm2", common(16, "srl")),
    ("the sign is lost for large counts", "vpsravd ymm3, ymm1, ymm2", on(32, lambda x, y: z.If(z.ULT(y, 32), x >> y, number(0, 32)))),
    ("counts modulo 32", "vpsllvd ymm3, ymm1, ymm2", on(32, lambda x, y: x << (y & 31))),
    ("counts modulo 64", "vpsrlvq xmm3, xmm1, xmm2", on(64, lambda x, y: z.LShR(x, y & 63))),
    ("counts modulo 64", "vpsllvq ymm3, ymm1, ymm2", on(64, lambda x, y: x << (y & 63))),
    ("counts modulo 32", "vpsrlvd xmm3, xmm1, xmm2", on(32, lambda x, y: z.LShR(x, y & 31))),
    ("the polynomial 0x11d", "vgf2p8mulb ymm3, ymm1, ymm2", on(8, clmul(0x11D))),
    ("a product of numbers", "vgf2p8mulb xmm3, xmm1, xmm2", on(8, lambda x, y: x * y)),
    ("rows from below", "vgf2p8affineqb ymm3, ymm1, ymm2, 0x63", affine(lambda i: i)),
    ("another bit of the mask", "vpblendvb ymm3, ymm1, ymm2, ymm9", by_mask(8, lambda m: z.Extract(6, 6, m) == 1)),
    ("any bit of the mask", "vblendvps ymm3, ymm1, ymm2, ymm9", by_mask(32, lambda m: m != 0)),
    ("the mask of 32-bit elements", "vblendvpd ymm3, ymm1, ymm2, ymm9", by_mask(32)),
    ("not again for the upper lane", "vpblendw ymm3, ymm1, ymm2, 0x35", lambda o: by_number(16, 16)(o)),
    ("the other source", "vpblendd ymm3, ymm1, ymm2, 0x35", lambda o: by_number(32)([o[0], o[2], o[1], o[3]])),
    ("four bits for eight elements", "vblendps ymm3, ymm1, ymm2, 0x35", by_number(32, 4)),
    ("two bits for four elements", "vblendpd ymm3, ymm1, ymm2, 0xc6", by_number(64, 2)),
    ("without signs", "vpcmpgtb ymm3, ymm1, ymm2", on(8, lambda x, y: z.If(z.UGT(x, y), number(-1, 8), number(0, 8)))),
    ("the other way round", "vpcmpgtq xmm3, xmm1, xmm2", on(64, lambda x, y: z.If(y > x, number(-1, 64), number(0, 64)))),
    ("one instead of all ones", "vpcmpeqw ymm3, ymm1, ymm2", on(16, lambda x, y: z.If(x == y, number(1, 16), number(0, 16)))),
    ("with signs", "vpminub ymm3, ymm1, ymm2", MANUAL["vpminsb"]), ("without signs", "vpmaxsd xmm3, xmm1, xmm2", MANUAL["vpmaxud"]), ("the smaller", "vpmaxuw ymm3, ymm1, ymm2", MANUAL["vpminuw"]),
    ("the lowest bits", "vpmovmskb ecx, ymm1", lambda o: z.ZeroExt(32, glue([z.Extract(0, 0, x) for x in cut(o[1], 8)]))),
    ("eight elements for four", "vmovmskpd ecx, ymm1", signs(32)),
    ("zeros before the element is put in", "vinsertps xmm3, xmm1, xmm2, 0x1e", functools.partial(insert, clear_first=True)),
    ("memory has four elements", f"vinsertps xmm3, xmm1, {mem(32)}, 0x98", functools.partial(insert, memory_has_lanes=True)),
    ("source and place exchanged", "vinsertps xmm3, xmm1, xmm2, 0x98", lambda o: insert([*o[:3], (o[3] >> 6 & 3) << 4 | (o[3] >> 4 & 3) << 6 | o[3] & 15])),
    ("the next element", "vextractps ecx, xmm1, 2", lambda o: pick(o[1], 32, 3)),
    ("bit 0 of the order", "vpermilpd ymm3, ymm1, ymm2", order_of(64, 0)),
    ("the order from the first source", "vpermilps ymm3, ymm1, ymm2", lambda o: order_of(32, 0)([o[0], o[2], o[1]])),
    ("the first source only", "vshufps ymm3, ymm1, ymm2, 0x1b", lambda o: MANUAL["vshufps"]([o[0], o[1], o[1], o[3]])),
    ("the same bits for both lanes", "vshufpd ymm3, ymm1, ymm2, 0xc6", in_lanes(lambda x, y, i, o: [pick(v, 64, o[3] >> s & 1) for v, s in ((x, 0), (y, 1))])),
    ("the upper halves", "vunpcklps ymm3, ymm1, ymm2", MANUAL["vunpckhps"]), ("the lower halves", "vunpckhpd ymm3, ymm1, ymm2", MANUAL["vunpcklpd"]),
    ("without signs", "vpmulhw ymm3, ymm1, ymm2", MANUAL["vpmulhuw"]), ("nothing is rounded", "vpmulhrsw ymm3, ymm1, ymm2", on(16, lambda x, y: rounded(x, y, 0))),
    ("signs exchanged", "vpmaddubsw ymm3, ymm1, ymm2", byte_products(z.SignExt, z.ZeroExt)), ("no signs", "vpmaddwd xmm3, xmm1, xmm2", on(32, lambda x, y: glue([number(0, 16)] * 2) + z.ZeroExt(16, cut(x, 16)[0]) * z.ZeroExt(16, cut(y, 16)[0]) + z.ZeroExt(16, cut(x, 16)[1]) * z.ZeroExt(16, cut(y, 16)[1]))),
    ("the least number becomes the largest", "vpabsb ymm3, ymm2", alone(8, lambda x: z.If(x == -128, number(127, 8), z.If(x < 0, -x, x)))),
    ("zero keeps the number", "vpsignw ymm3, ymm1, ymm2", on(16, lambda x, y: z.If(y < 0, -x, x))),
    ("a load keeps the old elements", f"vpmaskmovd ymm3, ymm1, {mem(256)}", lambda o, store: masked(32, lambda m, x: m)(o, store)),
    ("a store writes zeros", f"vpmaskmovq {mem(256)}, ymm1, ymm2", lambda o, store: masked(64, lambda m, x: number(0, 64))(o, store)),
    ("the sources exchanged", "vhsubps ymm3, ymm1, ymm2", lambda o: two_of("fsub", 32)([o[0], o[2], o[1]])),
    ("another order of the operands", "vfnmadd213ps ymm3, ymm1, ymm2", fused("231", 32, True, False)), ("the product is not negated", "vfnmadd231pd ymm3, ymm1, ymm2", fused("231", 64, False, False)),
]


class Solvers(unittest.TestCase):
    def forms(self, group):
        """The manual says the same, for all registers and all memory."""
        different, count, lines = {}, 0, [x for f in FORMS[group] for x in lines_of(f)]
        for line in lines:
            ins, got = executed(line)
            for name, question in pieces(line, got, expected(ins, MANUAL.get(mnemonic(line))), {"field": 8, "products": 16}.get(group, 32)):
                count += 1
                # A product of two unknown bytes is hard for solvers, one for each value of the first byte is not.
                for k in range(256) if mnemonic(line) == "vgf2p8mulb" and not z.is_false(z.simplify(question)) else [None]:
                    asked = question if k is None else solver.conj(question, z.BitVec("part0", 8) == k)
                    different.setdefault(solver.as_text([("", asked)])[0][1], f"{name} {k}")
        r = solver.decide([(name, text) for text, name in different.items()], jobs=1, budget_ms=60000, stop_early=False)
        self.assertEqual((r["failed"], r["missing"]), ({}, []))
        print(f"\n  {group}: {len(lines)} lines of {len({mnemonic(x) for x in lines})} instructions, {count} parts of results, both solvers prove the {r['queries']} different questions", flush=True)

    def refuted(self, queries):
        """Both solvers have to answer `sat`, each for itself."""
        r = solver.decide(queries, jobs=1, budget_ms=30000, stop_early=False)
        self.assertEqual({n for n, _ in queries} - set(r["failed"]), set(), "nobody noticed")
        self.assertEqual({n: a for n, a in r["failed"].items() if a != ("sat", "sat")}, {})
        return r["queries"]

    def test_one_wrong_bit_is_noticed(self):
        """In every form one bit of the manual's result is turned over."""
        rng, queries = random.Random(3), []
        for line in (x for forms in FORMS.values() for f in forms for x in lines_of(f)):
            ins, got = executed(line)
            at = rng.randrange(got.size())
            queries.append((f"{line} bit {at}", got != expected(ins, MANUAL.get(mnemonic(line))) ^ number(1 << at, got.size())))
        print(f"\n  both solvers refuse {self.refuted(queries)} forms with one wrong bit", flush=True)

    def test_wrong_definitions_are_noticed(self):
        """Mistakes that somebody could make with the manual next to him."""
        queries = [(f"{line}: {what}", (lambda ins, got: got != expected(ins, how))(*executed(line))) for what, line, how in WRONG]
        for line in ("vpsllw xmm3, xmm1, xmm2", "vgf2p8mulb xmm3, xmm1, xmm2", "vinsertps xmm3, xmm1, xmm2, 0x98", "vpblendvb xmm3, xmm1, xmm2, xmm9", "vpermilps xmm3, xmm1, 27", "vpcmpgtd xmm3, xmm1, xmm2"):
            ins, got = executed(line)
            queries.append((f"{line}: the upper half stays", got != z.Concat(z.Extract(255, 128, z.BitVec("ymm3", 256)), z.Extract(127, 0, expected(ins, MANUAL[mnemonic(line)])))))
        print(f"\n  both solvers refuse {self.refuted(queries)} wrong definitions", flush=True)

    def test_every_form_was_new_or_asked_for(self):
        """No form without a definition, and no instruction of `machine.py` that is only here by name."""
        by = {mnemonic(f) for forms in FORMS.values() for f in forms}
        special = {"vmovsd", "vmovlps", "vmovlpd", "vmovhps", "vmovhpd"}
        self.assertEqual(by - set(MANUAL) - special, set())
        self.assertEqual({x for x in by if getattr(M, x.upper()) not in X._EXEC}, set())
        # What is left of ADDED was there before this file, and `Meaning` of the other tests compares it with the processor.
        older = "ADD SUB MUL DIV SQRT MIN MAX CMP CVT FMADD PADDS PADDUS PSUBS PSUBUS PAVG PMULDQ PERM2 PERMD PERMPS PDPWSSD MOVSLDUP MOVSHDUP".split()
        older += "PHMINPOSUW PGATHER GATHER".split()  # reduce_isa.py and strided_isa.py do, and the tests of those
        older += "TESTP OVZX".split()  # test_evis_vec_coldexit.py compares vtestps and vtestpd, dynout_isa.py movzx of ah, bh, ch, dh
        rest = {X.MNEMONIC[k] for k in machine.ADDED} - {x.upper() for x in by}
        self.assertEqual({x for x in rest if not any(x[1:].startswith(o) for o in older)}, set())


_by_group(Solvers, Solvers.forms)


# -- loops as LLVM compiles them --------------------------------------------------------------------------------------------------

# name -> (bytes written per turn, read per turn, kind of data as in `loops_test.SHAPES`, instructions that its blocks are known for, the loop)
# (With `& 31` LLVM loads one byte of the count, and the plugin does not promise the three after the last one. The planner refuses.)
LOOPS = {
    "shl16": (2, 2, 0, "vpsllw", "put::<u16>(d, i, get::<u16>(s, i) << (a & 15));"),
    "sar16": (2, 2, 0, "vpsraw", "put::<i16>(d, i, get::<i16>(s, i) >> (a & 15));"),
    "shr32": (4, 4, 0, "vpsrld", "put::<u32>(d, i, get::<u32>(s, i) >> (a & 31));"),
    "sar32": (4, 4, 0, "vpsrad", "put::<i32>(d, i, get::<i32>(s, i) >> (a & 31));"),
    "shl64": (8, 8, 0, "vpsllq", "put::<u64>(d, i, get::<u64>(s, i) << (a & 63));"),
    "shr8": (1, 1, 0, "vpsrlw", "put::<u8>(d, i, get::<u8>(s, i) >> (a & 7));"),
    "each_shl8": (1, 2, 0, "vgf2p8mulb", "put::<u8>(d, i, get::<u8>(s, 2 * i) << (get::<u8>(s, 2 * i + 1) & 7));"),
    "each_shl32": (4, 8, 0, "vpsllvd", "let y = get::<u32>(s, 2 * i + 1); put::<u32>(d, i, get::<u32>(s, 2 * i) << y.min(31));"),
    "each_sar32": (4, 8, 0, "vpsravd", "let y = get::<u32>(s, 2 * i + 1); put::<i32>(d, i, get::<i32>(s, 2 * i) >> y.min(31));"),
    "choose": (1, 2, 0, "vpblendvb", "let x = get::<u8>(s, 2 * i); let y = get::<u8>(s, 2 * i + 1); put::<u8>(d, i, if x > y { x ^ 0x20 } else { y.wrapping_add(3) });"),
    "rgba": (16, 12, 1, "", "for k in 0..3 { put::<f32>(d, 4 * i + k, get::<f32>(s, 3 * i + k) * 0.5); } put::<f32>(d, 4 * i + 3, 1.0);"),
    "swizzle": (12, 16, 1, "", "let w = get::<f32>(s, 4 * i + 3); put::<f32>(d, 3 * i, get::<f32>(s, 4 * i + 2) * w); put::<f32>(d, 3 * i + 1, get::<f32>(s, 4 * i + 1)); put::<f32>(d, 3 * i + 2, get::<f32>(s, 4 * i) + w);"),
}


def source():
    prelude = (TOOLS / "pare_opt_x86_ext/test_loops.rs").read_text().split("loops! {")[0]
    return prelude + "\n".join(f"""#[no_mangle] pub unsafe extern "C" fn {n}(d: *mut u8, s: *const u8, n: usize, a: u64, b: u64) -> u64 {{
    let mut i = 0usize; while i < n {{ {body} i += 1; }} let _ = (a, b); i as u64
}}""" for n, (*_, body) in LOOPS.items())


class Blocks(unittest.TestCase):
    def test_loops_with_these_instructions(self):
        """Planned with every proof, by both solvers; then the lowered library writes the same bytes as rustc's own, page borders included."""
        path = loops_test.WORK / "isa_loops.rs"
        path.write_text(source())
        contracts, found = loops_test.survey(path, loops_test.WORK / "isa_survey")
        entries, evidence, rows = planner.make(contracts, found, 1, lambda x: x["function"] in LOOPS, force="any")
        refused = {r["function"]: r["why"] for r in rows if r["why"]}
        self.assertEqual({e["function"] for e in entries}, set(LOOPS), refused)
        for e in entries:
            self.assertTrue(all(p["proved"] and p["queries"] for p in evidence[e["proof"]]["proofs"]))
        used = {}
        for m in loops_test.kernels.survey(found):
            codes, of = machine.compiled(m["blocks"]), {x.get("turn"): x["function"] for x in m["loops"]}
            for key, turn in m["turns"].items():
                for b in turn["blocks"]:
                    if isinstance(b, dict) and b["name"] in codes:
                        used.setdefault(of.get(key), set()).update(X.MNEMONIC[i.mnemonic].lower() for i in machine.decode(codes[b["name"]]))
        for name, (_, _, _, known, _) in LOOPS.items():
            self.assertTrue(not known or known in used[name], (name, used[name]))
        so, log = loops_test.lowered(path, "isa_lowered", entries)
        self.assertEqual({k: {a for a, _ in v} for k, v in log.items()}, dict.fromkeys(LOOPS, {"lowered"}), log)
        plain = loops_test.rustc(path, loops_test.WORK / "isa_plain")
        calls, nans = loops_test.exact(self, plain, so, {n: (w, 0, r, 0, kind, (0, 1)) for n, (w, r, kind, *_) in LOOPS.items()}, last=120)
        print(f"\n  {len(entries)} loops planned and proved, {calls:,} calls with the same result; other NaNs: {nans or 'none'}", flush=True)


def setUpModule():
    machine.quiet()
    if any("Blocks" in x for x in sys.argv[1:]) or not sys.argv[1:]:
        loops_test.setUpModule()


def tearDownModule():
    if loops_test.WORK.name.isdigit():
        loops_test.tearDownModule()


if __name__ == "__main__":
    unittest.main(verbosity=2)

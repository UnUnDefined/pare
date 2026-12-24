"""A body and the loop around it as machine code.

    size_t kernel(const uint8_t *src, uint8_t *dst, size_t n)

writes dst[i] = f(src[i]) for i = 0, 1, 2 ... and returns how many bytes it wrote: n, or the index of the first byte that is not
legal. It does what this loop does, for all inputs, wherever src and dst are:

    for (i = 0; i < n; i++) { if (!legal[src[i]]) break; dst[i] = table[src[i]]; }     (without the test for a plain map)

It may read all of src[0..n) even if it stops early. It never writes a byte that the loop would not write.

    1. up to 8 bytes one by one. Short inputs and early stops end here and never load a constant.
    2. 32 bytes at a time: load, test all 32, leave before the store if one is not legal, body, store.
    3. the rest one by one, by the same instructions as 1. This is also where a block with a bad byte goes.

Step 2 is skipped if dst starts 1 to 31 bytes after src: then the loop reads bytes that it has just written. Every other overlap is
fine, dst == src included, because a block is loaded before anything of it is stored.
"""
import dataclasses
import functools

import iced_x86 as iced

from pare_x86_core import elf
from pare_x86_core.solver import digest

from . import program as P

PEEL = 8
SPOTS = ("setup", "check", "body")
VEX = {"xor": "vpxor", "and": "vpand", "or": "vpor", "add": "vpaddb", "sub": "vpsubb", "subs": "vpsubusb", "adds": "vpaddusb", "min": "vpminub", "max": "vpmaxub", "eq": "vpcmpeqb", "gt": "vpcmpgtb"}
SWAPS = {"xor", "and", "or", "add", "adds", "min", "max", "eq"}
READ = {"ones": ["vpmovmskb ecx, {0}", "cmp ecx, -1"], "zeros": ["vptest {0}, {0}"], "sign": ["vpmovmskb ecx, {0}", "test ecx, ecx"]}

SKELETON = """
    xor eax, eax
    lea r8, [rip + .Ltable]
    mov r9, rdx
    mov rcx, rsi
    sub rcx, rdi
    dec rcx
    cmp rcx, 31
    jb .Lmore
    cmp rdx, {least}
    jb .Lmore
    mov r9d, {peel}
.Lmore:
    cmp rax, r9
    jae .Lnext
.Lscalar:
    movzx ecx, byte ptr [rdi + rax]
{legal}    movzx ecx, byte ptr [r8 + rcx]
    mov byte ptr [rsi + rax], cl
    inc rax
    cmp rax, r9
    jb .Lscalar
.Lnext:
    cmp r9, rdx
    jae .Ldone
    lea r9, [rdx - 32]
.Lsetup_in:
{setup}.Lsetup_out:
    .p2align 5
.Lloop:
    vmovdqu ymm0, ymmword ptr [rdi + rax]
.Lcheck_in:
{check}.Lcheck_out:
{leave}.Lbody_in:
{body}.Lbody_out:
    vmovdqu ymmword ptr [rsi + rax], ymm0
    add rax, 32
    cmp rax, r9
    jbe .Lloop
.Lleave:
    vzeroupper
    mov r9, rdx
    jmp .Lmore
.Ldone:
    ret
.Lend:
    .p2align 5
.Ltable:
{table}{constants}"""


@dataclasses.dataclass(frozen=True)
class Kernel:
    symbol: str
    kind: str  # map or checked
    table: bytes  # 0 for bytes that are not legal
    legal: int
    body: tuple
    checker: tuple  # (reading, program), or () for a map
    asm: str
    code_bytes: bytes
    labels: dict = dataclasses.field(compare=False, repr=False)
    instructions: int = 0  # in the loop, for body and test together


class Full(Exception):
    """Not enough registers for this many constants."""


def _constant(s):
    """The 32 bytes behind a step, or None."""
    op = s[0]
    return bytes([s[1]]) * 32 if op == "k" else s[1] * 2 if op == "shuf" else s[1].to_bytes(8, "little") * 4 if op in P.GFNI else b"\x0f" * 32 if op == "srl4" else None


def join(first, second):
    """Both programs as one, what they have in common computed once: (steps, result of the first, result of the second)."""
    steps, at = [], []
    for p in (first, second):
        r = [0]
        for s in p:
            n = {"k": 2, "shuf": 2, "aff": 3, "inv": 3}.get(s[0], 1)  # arguments from here on are registers
            t = (*s[:n], *(r[a] for a in s[n:]))
            if t not in steps:
                steps.append(t)
            r.append(steps.index(t) + 1)
        at.append(r[-1])
    return tuple(steps), at[0], at[1]


def _arguments(s):
    return s[1:] if s[0] in P.OPS else s[1:] if s[0] == "srl4" else s[2:] if s[0] == "shuf" else s[3:] if s[0] in P.GFNI else ()


def _allocate(steps, split, tested, result, held):
    """(setup, test, body, constants, register of the test's result). The first `split` steps are the test. `held` constants stay in
    registers, the others are read from memory in every turn. Raises Full if that leaves too few registers."""
    is_k = lambda a: a > 0 and steps[a - 1][0] == "k"  # noqa: E731
    last = {a: i for i, s in enumerate(steps) for a in _arguments(s)}
    if tested is not None:
        last[tested] = max(last.get(tested, 0), split - 0.5)
    last[result] = len(steps)
    uses = {}  # constant -> [has to be in a register, number of uses]
    for s in steps:
        if s[0] in P.OPS:
            for n, a in enumerate(_arguments(s)):
                if is_k(a):
                    u = uses.setdefault(_constant(steps[a - 1]), [False, 0])
                    u[0] |= n == 0 and s[0] not in SWAPS
                    u[1] += 1
        elif s[0] != "k":
            u = uses.setdefault(_constant(s), [False, 0])
            u[0] |= s[0] == "shuf"
            u[1] += 1
    if is_k(result):
        uses.setdefault(_constant(steps[result - 1]), [False, 1])
    data = sorted(uses, key=lambda c: (not uses[c][0], -uses[c][1]))
    home = {c: 15 - i for i, c in enumerate(data[:held])}
    free, place, parts, spot = set(range(1, 16)) - set(home.values()), {0: 0}, ([], []), None

    def take(want=None):
        if not free:
            raise Full("this body needs too many registers")
        r = want if want in free else min(free)
        free.discard(r)
        return r

    def memory(c):
        return f"ymm{home[c]}" if c in home else f"ymmword ptr [rip + .Lc{data.index(c)}]"

    for i, s in enumerate(steps):
        if i == split and tested is not None:
            spot = place[tested]
        op, text, loaded = s[0], parts[i >= split], []
        if op == "k":
            continue

        def register(c):
            if c in home:
                return memory(c)
            loaded.append(take())
            text.append(f"vmovdqa ymm{loaded[-1]}, {memory(c)}")
            return f"ymm{loaded[-1]}"

        args = _arguments(s)
        if op in P.OPS:
            if op in SWAPS and is_k(args[0]):
                args = args[::-1]
            of = [_constant(steps[a - 1]) if is_k(a) else None for a in args]
            sources = [f"ymm{place[args[0]]}" if of[0] is None else register(of[0]), f"ymm{place[args[1]]}" if of[1] is None else memory(of[1])]
        elif op == "shuf":
            sources = [register(_constant(s)), f"ymm{place[args[0]]}"]
        else:
            sources = [f"ymm{place[args[0]]}", memory(_constant(s))]
        free.update(loaded)
        for a in [a for a in place if last.get(a, -1) <= i]:
            free.add(place.pop(a))
        d = f"ymm{take(0 if i + 1 == len(steps) else None)}"
        place[i + 1] = int(d[3:])
        if op == "srl4":
            text += [f"vpsrlw {d}, {sources[0]}, 4", f"vpand {d}, {d}, {sources[1]}"]
        elif op in P.GFNI:
            text.append(f"{'vgf2p8affineqb' if op == 'aff' else 'vgf2p8affineinvqb'} {d}, {sources[0]}, {sources[1]}, {s[2]}")
        else:
            text.append(f"{'vpshufb' if op == 'shuf' else VEX[op]} {d}, {', '.join(sources)}")
    if tested is not None and spot is None:
        spot = place[tested]
    at = memory(_constant(steps[result - 1])) if is_k(result) else f"ymm{place[result]}"
    if at != "ymm0":
        parts[1].append(f"vmovdqa ymm0, {at}")
    return [f"vmovdqa ymm{r}, ymmword ptr [rip + .Lc{data.index(c)}]" for c, r in home.items()], *parts, data, spot


def text_of(kind, table, legal, body, checker):
    """(assembly, instructions in the loop for test and body)"""
    checked = kind == "checked"
    steps, tested, result = join(checker[1] if checked else (), body)
    split = len(join(checker[1], ())[0]) if checked else 0
    for held in range(15, -1, -1):
        try:
            setup, check, main, data, spot = _allocate(steps, split, tested if checked else None, result, held)
            break
        except Full:
            if not held:
                raise
    if checked:
        check += [t.format(f"ymm{spot}") for t in READ[checker[0]]]
    return frame(kind, setup, check, main, table, legal, data), P.cost(steps)


def frame(kind, setup, check, body, table, legal, data):
    """The loop with these lines in its three spots."""
    checked = kind == "checked"
    lines = lambda x: "".join(f"    {t}\n" for t in x)  # noqa: E731
    rows = lambda b: "".join("    .byte " + ",".join(map(str, b[i:i + 32])) + "\n" for i in range(0, len(b), 32))  # noqa: E731
    flags = bytes(legal >> i & 1 for i in range(256)) if checked else b""
    return SKELETON.format(
        peel=PEEL, least=PEEL + 32, setup=lines(setup), check=lines(check), body=lines(body), leave="    jne .Lleave\n" if checked else "",
        legal="    cmp byte ptr [r8 + rcx + 256], 0\n    je .Ldone\n" if checked else "",
        table=rows(table + flags), constants="".join(f".Lc{i}:\n{rows(c)}" for i, c in enumerate(data)))


@functools.lru_cache(512)
def kernel(kind, table, legal, body, checker=()):
    """The kernel for a body that was checked, and for a checker that was checked. Both are checked once more."""
    if kind not in ("map", "checked") or not P.check(body, table, legal):
        raise ValueError("this body does not compute the table")
    if kind == "checked" and not P.check_checker(*checker, legal):
        raise ValueError("this test does not find the legal bytes")
    clean = bytes(y if legal >> x & 1 else 0 for x, y in enumerate(table))
    asm, n = text_of(kind, clean, legal, body, checker)
    symbol = "pare_map_" + digest(repr((kind, clean, legal, body, checker)).encode())[:16]
    code, labels = elf.assemble(symbol, asm)
    return Kernel(symbol, kind, clean, legal, body, checker, asm, code, labels, n)


def choose(kind, table, legal, bodies, checkers):
    """The pair of body and test that is cheapest together: they may share steps, x >> 4 for example."""
    if kind == "map":
        return kernel(kind, table, legal, bodies[0].program)
    _, b, c = min(((P.cost(join(c[1], b.program)[0]), i, j), b, c) for i, b in enumerate(bodies) for j, c in enumerate(checkers))
    return kernel(kind, table, legal, b.program, c)


# -- what is around the spots -------------------------------------------------------------------------------------------------

def spots(k):
    """name -> (start, end) of the three places that differ from kernel to kernel"""
    return {n: (k.labels[f".L{n}_in"], k.labels[f".L{n}_out"]) for n in SPOTS}


def decode(k):
    """offset -> instruction, without the data at the end"""
    return {i.ip: i for i in iced.Decoder(64, k.code_bytes[:k.labels[".Lend"]], ip=0)}


def outline(k):
    """Everything outside the spots, with names for places in the code, so that two kernels can be compared."""
    inside, names = spots(k), {}
    for n in ("more", "scalar", "next", "loop", "leave", "done", "table"):
        names[k.labels[f".L{n}"]] = n
    out = []
    for ip, i in decode(k).items():
        out += [f"<{n}>" for n, (a, _) in inside.items() if a == ip]
        if ip in names:
            out.append(names[ip] + ":")
        if any(a <= ip < b for a, b in inside.values()) or i.mnemonic == iced.Mnemonic.NOP:
            continue
        near = i.op_count and i.op_kind(0) == iced.OpKind.NEAR_BRANCH64
        far = i.is_ip_rel_memory_operand
        if near or far:
            out.append(f"{i.mnemonic if near else i.code} {[i.op_register(n) for n in range(i.op_count) if i.op_kind(n) == iced.OpKind.REGISTER]} {names[i.near_branch_target if near else i.ip_rel_memory_address]}")
        else:
            out.append(f"{i.code} {i}")
    return tuple(out)

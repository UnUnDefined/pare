"""The little language of the synthesizer, what every step means, and the check of a program against the table it was made for.

A program is a tuple of steps. Register 0 is the input byte x, step i writes register i + 1, the last register is the result.

    ("k", c)            a constant                             no instruction in the loop
    (op, a, b)          op of two registers                    1   op: xor and or add sub subs adds min max eq gt
    ("srl4", a)         a >> 4                                 2   vpsrlw + vpand
    ("shuf", t, a)      t[a & 15], and 0 if a > 127            1   vpshufb
    ("aff", m, c, a)    matrix m times a, xor c, over GF(2)    1   vgf2p8affineqb
    ("inv", m, c, a)    the same for the inverse of a          1   vgf2p8affineinvqb

These formulas were written from Intel's manual, not from `native/synth.rs`: a slip there shows up here. `check` costs some
microseconds, so nobody has to remember whether a program was checked: it is checked every time it is used.
"""
import functools
import operator

ALL = (1 << 256) - 1
OPS = ("xor", "and", "or", "add", "sub", "subs", "adds", "min", "max", "eq", "gt")
GFNI = ("aff", "inv")
IDENTITY = bytes(range(256))
_LOW, _HIGH = int.from_bytes(b"\x7f" * 256, "little"), int.from_bytes(b"\x80" * 256, "little")


def signed(x):
    return x - 256 if x > 127 else x


SCALAR = {
    "xor": operator.xor, "and": operator.and_, "or": operator.or_, "min": min, "max": max,
    "add": lambda a, b: (a + b) & 255, "sub": lambda a, b: (a - b) & 255,
    "subs": lambda a, b: a - b if a > b else 0, "adds": lambda a, b: min(a + b, 255),
    "eq": lambda a, b: 255 * (a == b), "gt": lambda a, b: 255 * (signed(a) > signed(b)),
}


def _times(a, b):
    """Product in GF(2^8) modulo x^8 + x^4 + x^3 + x + 1."""
    r = 0
    for i in range(8):
        if b >> i & 1:
            r ^= a << i
    for i in range(14, 7, -1):
        if r >> i & 1:
            r ^= 0x11B << i - 8
    return r


INVERSE = [0] * 256
for _a in range(1, 256):
    if not INVERSE[_a]:
        INVERSE[_a] = next(b for b in range(1, 256) if _times(_a, b) == 1)
        INVERSE[INVERSE[_a]] = _a
INVERSE = bytes(INVERSE)


@functools.lru_cache(4096)
def affine_table(m, c):
    """Bit i of the result is the parity of x and byte 7 - i of the matrix. By columns: what a single bit of x adds."""
    t = [c]
    for j in range(8):
        column = sum((m >> 8 * (7 - i) + j & 1) << i for i in range(8))
        t += [y ^ column for y in t]
    return bytes(t)


@functools.lru_cache(4096)
def _with_constant(op, c, left):
    f = SCALAR[op]
    return bytes(f(c, x) for x in range(256)) if left else bytes(f(x, c) for x in range(256))


_SRL4 = bytes(x >> 4 for x in range(256))


def _wide(op, a, b):
    """256 bytes at once in big integers, for the operations that have no carry to lose."""
    a, b = int.from_bytes(a, "little"), int.from_bytes(b, "little")
    if op == "xor":
        r = a ^ b
    elif op == "and":
        r = a & b
    elif op == "or":
        r = a | b
    elif op == "add":
        r = (a & _LOW) + (b & _LOW) ^ (a ^ b) & _HIGH
    else:  # sub
        r = (a | _HIGH) - (b & _LOW) ^ (a ^ ~b) & _HIGH
    return r.to_bytes(256, "little")


def run(program, x=IDENTITY):
    """The results for the bytes of x (256 of them), as bytes."""
    r, constant = [x], [None]
    for s in program:
        op, c = s[0], None
        if op == "k":
            c = s[1]
            v = bytes([c]) * len(x)
        elif op == "srl4":
            v = r[s[1]].translate(_SRL4)
        elif op == "shuf":
            v = r[s[2]].translate(s[1] * 8 + bytes(128))
        elif op == "aff":
            v = r[s[3]].translate(affine_table(s[1], s[2]))
        elif op == "inv":
            v = r[s[3]].translate(INVERSE).translate(affine_table(s[1], s[2]))
        elif constant[s[2]] is not None:
            v = r[s[1]].translate(_with_constant(op, constant[s[2]], False))
        elif constant[s[1]] is not None:
            v = r[s[2]].translate(_with_constant(op, constant[s[1]], True))
        elif op in ("xor", "and", "or", "add", "sub") and len(x) == 256:
            v = _wide(op, r[s[1]], r[s[2]])
        else:
            v = bytes(map(SCALAR[op], r[s[1]], r[s[2]]))
        r.append(v)
        constant.append(c)
    return r[-1]


@functools.lru_cache(4096)
def spread(legal):
    """The bit set as a mask with 255 for every byte in it, for one comparison of big integers."""
    return int.from_bytes(bytes(255 if legal >> i & 1 else 0 for i in range(256)), "little")


def check(program, table, legal=ALL):
    """Does the program give table[x] for all legal x? All 256 results are computed."""
    return well_formed(program) and not (int.from_bytes(run(program), "little") ^ int.from_bytes(table, "little")) & spread(legal)


READINGS = {  # how the result of a checker says that x is legal
    "ones": bytes(255 if i == 255 else 0 for i in range(256)),
    "zeros": bytes(255 if i == 0 else 0 for i in range(256)),
    "sign": bytes(255 if i < 128 else 0 for i in range(256)),
}


def check_checker(reading, program, legal):
    """Exactly the legal bytes are called legal. With `ones` all others must give 0: the loop looks at one bit of a byte only."""
    if not well_formed(program):
        return False
    r = run(program)
    return int.from_bytes(r.translate(READINGS[reading]), "little") == spread(legal) and (reading != "ones" or set(r) <= {0, 255})


def well_formed(program):
    try:
        for i, s in enumerate(program):
            op = s[0]
            ok = (op == "k" and len(s) == 2 and 0 <= s[1] < 256 or op in OPS and len(s) == 3 and 0 <= min(s[1:]) and max(s[1:]) <= i
                  or op == "srl4" and len(s) == 2 and 0 <= s[1] <= i or op == "shuf" and len(s) == 3 and type(s[1]) is bytes and len(s[1]) == 16 and 0 <= s[2] <= i
                  or op in GFNI and len(s) == 4 and 0 <= s[1] < 1 << 64 and 0 <= s[2] < 256 and 0 <= s[3] <= i)
            if not ok:
                return False
    except TypeError:
        return False
    return True


def cost(program):
    """Instructions in the loop. Constants are loaded once, before it."""
    return sum(0 if s[0] == "k" else 2 if s[0] == "srl4" else 1 for s in program)


def features(program):
    return {"avx2", "gfni"} if any(s[0] in GFNI for s in program) else {"avx2"}


def text(program):
    out = []
    for s in program:
        op = s[0]
        out.append(f"k:{s[1]:02x}" if op == "k" else f"srl4:{s[1]}" if op == "srl4" else f"shuf:{s[1].hex()}:{s[2]}" if op == "shuf"
                   else f"{op}:{s[1]:016x}:{s[2]:02x}:{s[3]}" if op in GFNI else f"{op}:{s[1]},{s[2]}")
    return ";".join(out)


def parse(t):
    out = []
    for s in t.split(";") if t else []:
        op, *a = s.split(":")
        if op == "k":
            out.append((op, int(a[0], 16)))
        elif op == "srl4":
            out.append((op, int(a[0])))
        elif op == "shuf":
            out.append((op, bytes.fromhex(a[0]), int(a[1])))
        elif op in GFNI:
            out.append((op, int(a[0], 16), int(a[1], 16), int(a[2])))
        elif op in OPS:
            out.append((op, *map(int, a[0].split(","))))
        else:
            raise ValueError(f"no such step: {op}")
    return tuple(out)


def show(program):
    """For people."""
    out = []
    for i, s in enumerate(program):
        op = s[0]
        n = lambda a: "x" if a == 0 else f"0x{program[a - 1][1]:02x}" if program[a - 1][0] == "k" else f"r{a}"  # noqa: E731
        if op != "k":
            out.append(f"r{i + 1} = " + (f"{n(s[1])} >> 4" if op == "srl4" else f"T[{n(s[2])}]" if op == "shuf" else f"{'M' if op == 'aff' else 'M inverse'}({n(s[3])}) ^ 0x{s[2]:02x}" if op in GFNI
                                         else f"{op}({n(s[1])}, {n(s[2])})"))
    return ", ".join(out) or "x"

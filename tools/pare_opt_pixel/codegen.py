"""From lanes of 16 bits to an AVX2 kernel in assembly.

A kernel is `void f(source pointers..., target pointers..., n)` with the calling convention of System V, and n in r10 if there are six
pointers. n is a multiple of 16 and not 0. Each round of the loop reads 16 turns from every source, computes, and then writes 16 turns to every target, so a
source may be the target. It reads and writes nothing outside of `windows`.

    load      data of one element per turn is widened; interleaved data is cut into pieces of 16 bytes per half register,
              and one `vpshufb` per piece picks an element out
    compute   the operations of `refit.Op`, each once
    store     `vpackuswb` for bytes, then `vpshufb` puts the elements of a turn next to each other

Registers are given out along one straight line. Constants stay in memory behind the code unless a register is left for them.
"""
import dataclasses
import random
import struct

from . import refit
from .refit import WIDTH, No, need

TURNS = 16
POINTERS = ("rdi", "rsi", "rdx", "rcx", "r8", "r9", "r10")  # the counter comes after the last pointer


@dataclasses.dataclass(frozen=True)
class Code:
    plan: refit.Plan
    text: str  # assembly, Intel syntax, labels start with .L
    windows: tuple  # bytes of each pointer that one round may touch, sources first
    steps: tuple  # bytes that each pointer moves on by per round
    counts: dict  # instructions of the loop by name


def windows(k):
    """(bytes from its first element that 16 turns may touch, bytes it moves on by) for each pointer. The plugin always leaves one
    more turn to the loop, so everything up to the first element of that turn is there."""
    sides = []
    for s in k.sources:
        w = WIDTH[s.kind]
        sides.append((max((TURNS - 1) * s.step + s.at[-1] + 1, TURNS * s.step) * w, TURNS * s.step * w))
    for t in k.targets:
        sides.append((TURNS * t.step * WIDTH[t.kind],) * 2)
    return sides


class Line:
    """Instructions on registers without number"""

    def __init__(self):
        self.rows, self.made, self.count = [], {}, 0  # (name, target or None, [sources: int, constant, text])

    def put(self, name, *a, out=True):
        key = name, a
        if out and key in self.made:
            return self.made[key]
        self.count += 1
        self.rows.append((name, self.count if out else None, a))
        self.made[key] = self.count
        return self.count


def rows16(*k):
    """A constant: these numbers of 16 bits over and over"""
    return b"".join(struct.pack("<H", x & 65535) for x in k) * (16 // len(k))


def rows32(k):
    return struct.pack("<I", k & 0xFFFFFFFF) * 8


def pieces(size):
    """Where the pieces of 16 bytes start that cover `size` bytes"""
    return [min(a, size - 16) for a in range(0, size, 16)]


class Maker:
    def __init__(self, plan, order=None):
        self.k, self.plan, self.line, self.memo = plan.kernel, plan, Line(), {}
        self.shuffle = order

    def source(self, g, at):
        """16 lanes: element `at` of 16 turns of source g"""
        s, name = self.k.sources[g], POINTERS[g]
        w = WIDTH[s.kind]
        if s.step == 1:
            return self.line.put("vpmovzxbw" if w == 1 else "vmovdqu", f"{'xmmword' if w == 1 else 'ymmword'} ptr [{name} + {at * w}]")
        half, out = 8 * s.step * w, None
        for a in pieces(half):
            mask = []
            for turn in range(8):
                byte = (turn * s.step + at) * w - a
                mask += [byte if 0 <= byte < 16 else 128, 128 if w == 1 else byte + 1 if 0 <= byte < 16 else 128]
            if set(mask) == {128}:
                continue
            if half == 16:
                x = self.line.put("vmovdqu", f"ymmword ptr [{name}]")
            else:
                x = self.line.put("vmovdqu", f"xmmword ptr [{name} + {a}]", "xmm")
                x = self.line.put("vinserti128", x, f"xmmword ptr [{name} + {a + half}]", "1")
            x = self.line.put("vpshufb", x, bytes(mask) * 2)
            out = x if out is None else self.line.put("vpor", out, x)
        return out

    TWO = {"add": "vpaddw", "sub": "vpsubw", "adds": "vpaddsw", "subs": "vpsubsw"}
    ONE = {"mullo": "vpmullw", "mulhrs": "vpmulhrsw", "mulhi": "vpmulhw", "mulhu": "vpmulhuw", "max": "vpmaxsw", "min": "vpminsw"}
    SHIFT = {"sll": "vpsllw", "sra": "vpsraw", "srl": "vpsrlw", "dsll": "vpslld", "dsra": "vpsrad"}

    def lane(self, x):
        """The register of an Op, or two of them (turns 0-3 and 8-11, turns 4-7 and 12-15) if it is wide"""
        if x not in self.memo:
            self.memo[x] = self._lane(x)
        return self.memo[x]

    def _lane(self, x):
        put = self.line.put
        if x.name == "in":
            return self.source(*x.k)
        if x.name == "const":
            return rows16(*x.k)
        if x.name == "dconst":
            return (rows32(*x.k),) * 2
        a = [self.lane(y) for y in x.a]
        if x.name in self.TWO:
            if isinstance(a[0], bytes):
                need(x.name in ("add", "adds"), "a constant minus a lane")
                a.reverse()
            return put(self.TWO[x.name], *a)
        if x.name == "sll" and x.k == (1,):
            return put("vpaddw", a[0], a[0])
        if x.name in self.ONE:
            return put(self.ONE[x.name], a[0], rows16(*x.k))
        if x.name in ("sll", "sra", "srl"):
            return put(self.SHIFT[x.name], a[0], str(x.k[0]))
        if x.name == "madd":
            if isinstance(a[0], bytes):
                raise No("a constant in front of a lane")
            return tuple(put("vpmaddwd", put(n, *a), rows16(*x.k)) for n in ("vpunpcklwd", "vpunpckhwd"))
        if x.name in ("dadd", "dsub"):
            if isinstance(a[0][0], bytes):
                need(x.name == "dadd", "a constant minus a lane")
                a.reverse()
            return tuple(put("vpaddd" if x.name == "dadd" else "vpsubd", p, q) for p, q in zip(*a))
        if x.name in self.SHIFT:
            return tuple(put(self.SHIFT[x.name], p, str(x.k[0])) for p in a[0])
        if x.name == "packs":
            return put("vpackssdw", *a[0])
        raise No(f"no instruction for {x.name}")

    def target(self, g, lanes):
        """Stores for the elements of 16 turns"""
        t, put = self.k.targets[g], self.line.put
        name, w = POINTERS[len(self.k.sources) + g], WIDTH[t.kind]
        lanes = [put("vmovdqa", x) if isinstance(x, bytes) else x for x in lanes]
        half = 8 * t.step * w
        if t.step == 1 and w == 1:
            top = put("vextracti128", lanes[0], "1")
            return [("vpackuswb", (lanes[0], top, "xmm"), f"xmmword ptr [{name}]")]
        # where the bytes of element c of turn j of a half are: (register, byte in the half)
        if w == 1:
            pairs = [put("vpackuswb", lanes[i], lanes[min(i + 1, len(lanes) - 1)]) for i in range(0, len(lanes), 2)]
            place = lambda c, j, b: (pairs[c // 2], 8 * (c % 2) + j)  # noqa: E731
        else:
            place = lambda c, j, b: (lanes[c], 2 * j + b)  # noqa: E731
        out = []
        for a in pieces(half):
            want = [place(i % (t.step * w) // w, i // (t.step * w), i % w) for i in range(a, a + 16)]
            x = None
            for r in dict.fromkeys(r for r, _ in want):
                mask = [b if q == r else 128 for q, b in want]
                y = r if mask == list(range(16)) else put("vpshufb", r, bytes(mask) * 2)
                x = y if x is None else put("vpor", x, y)
            if half == 16:
                out.append(("vmovdqu", (x,), f"ymmword ptr [{name}]"))
            else:
                out.append(("vmovdqu", (x, "xmm"), f"xmmword ptr [{name} + {a}]"))
                out.append(("vextracti128", (x, "1"), f"xmmword ptr [{name} + {a + half}]"))
        return out

    def rows(self):
        """Everything of one round: (name, target register or None, operands, address to store to or None)"""
        stores = []
        order = list(range(len(self.plan.lanes)))
        if self.shuffle:
            self.shuffle.shuffle(order)
        for i in order:
            self.lane(self.plan.lanes[i])
        for g in range(len(self.k.targets)):
            stores += self.target(g, [self.lane(x) for ((h, _), _), x in zip(self.k.outputs, self.plan.lanes) if h == g])
        rows = [(n, out, a, None) for n, out, a in self.line.rows]
        for n, a, address in stores:
            if n == "vpackuswb":
                self.line.count += 1
                rows.append((n, self.line.count, a, None))
                rows.append(("vmovdqu", None, (self.line.count, "xmm"), address))
            else:
                rows.append((n, None, a, address))
        return rows


def late(rows):
    """The same rows with everything that is only copied or loaded moved down to where it is first used"""
    out, waiting = [], {}

    def flush(r):
        if r in waiting:
            row = waiting.pop(r)
            for x in row[2]:
                if isinstance(x, int):
                    flush(x)
            out.append(row)
    for row in rows:
        if row[1] is not None:
            waiting[row[1]] = row
            continue
        for x in row[2]:
            if isinstance(x, int):
                flush(x)
        out.append(row)
    return out


def colour(rows):
    """Registers 0 to 15 for the numbers in `rows`, or None if they do not suffice. Returns (number -> register, how many)."""
    last = {}
    for i, (_, _, a, _) in enumerate(rows):
        for x in a:
            if isinstance(x, int):
                last[x] = i
    free, at, most = list(range(16)), {}, 0
    for i, (_, out, a, _) in enumerate(rows):
        for x in {x for x in a if isinstance(x, int)}:
            if last[x] == i:
                free.append(at[x])
        free.sort()
        if out is not None:
            if not free:
                return None
            at[out] = free.pop(0)
            most = max(most, at[out] + 1)
            if out not in last:
                free.append(at[out])
    return at, most


def generate(plan):
    """The kernel of a plan. Among some orders of the instructions, the one with the fewest registers."""
    best = None
    for seed in range(12):
        rows = Maker(plan, random.Random(seed) if seed else None).rows()
        for r in (rows, late(rows)):
            if any(a[3] and any("ptr" in str(x) for b in r[i:] for x in b[2]) for i, a in enumerate(r)):
                continue  # something is loaded after a store
            got = colour(r)
            if got and (best is None or got[1] < best[1][1]):
                best = r, got
    need(best, "more than 16 registers")
    rows, (at, most) = best
    k = plan.kernel
    uses = {}
    for _, _, a, _ in rows:
        for x in a:
            if isinstance(x, bytes):
                uses[x] = uses.get(x, 0) + 1
    ranked = sorted(uses, key=lambda x: (-uses[x], x))
    kept = {x: 15 - i for i, x in enumerate(ranked[:16 - most])}
    label = {x: f".Lk{i}" for i, x in enumerate(sorted(uses))}
    head = [f"vmovdqa ymm{r}, ymmword ptr [rip + {label[x]}]" for x, r in kept.items()]

    def operand(x, size):
        if isinstance(x, int):
            return f"{size}mm{at[x]}"
        if isinstance(x, bytes):
            return f"{size}mm{kept[x]}" if x in kept else f"{size}mmword ptr [rip + {label[x]}]"
        return x
    body = []
    for name, out, a, address in rows:
        size = "x" if a[-1] == "xmm" else "y"
        a = a[:-1] if a[-1] == "xmm" else a
        if name == "vinserti128":
            ops = [f"ymm{at[out]}", f"ymm{at[a[0]]}", *a[1:]]
        elif name == "vextracti128":
            ops = [address or f"xmm{at[out]}", f"ymm{at[a[0]]}", a[1]]
        else:
            ops = [address or f"{size}mm{at[out]}", *(operand(x, size) for x in a)]
        body.append(f"{name} {', '.join(ops)}")
    shape = windows(k)
    need(len(shape) < len(POINTERS), "more than six pointers")
    n = POINTERS[len(shape)]
    moves = [f"add {POINTERS[i]}, {step}" for i, (_, step) in enumerate(shape)]
    text = "\n".join([*head, ".p2align 6", ".Lround:", *body, *moves, f"sub {n}, {TURNS}", "jne .Lround", "vzeroupper", "ret"])
    if uses:
        text += "\n.p2align 5\n" + "\n".join(f"{label[x]}:\n.byte {','.join(map(str, x))}" for x in sorted(uses))
    counts = {}
    for r in body + moves:
        counts[r.split()[0]] = counts.get(r.split()[0], 0) + 1
    return Code(plan, text + "\n", tuple(w for w, _ in shape), tuple(s for _, s in shape), counts)

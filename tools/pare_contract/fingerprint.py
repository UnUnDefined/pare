"""What a region does on concrete inputs: fast, free of side effects, and never a proof.

    python3 -B tools/pare_contract/fingerprint.py <file or directory of contracts> ...

`Program` turns the expression graph of a contract into straight-line Python on plain integers. It builds
no terms and calls no solver, and one run takes microseconds. It means exactly what the checker means
(`verify.Builder.apply`), so a property that fails here on an input that meets the contract's own
conditions is false. The other direction is worth nothing: a property that holds on every sample is a
guess, and only `hacks.gate` can turn it into a fact.

`signature` sums up a region in facts and guesses, for people and for plug-ins that want to know where to
look. It never says "unknown": what is not understood is at least described by what depends on what.
"""
import random
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pare_contract import region as regions, schema, verify  # noqa: E402
from pare_contract.verify import mask, signed  # noqa: E402

VOLATILE = ("load", "mem_result", "call_exit", "call_out")  # atoms that are new in every turn
BYTES = bytes(range(256))


# -- operators on integers -----------------------------------------------------------------------

def _ctz(x, w):
    return (x & -x).bit_length() - 1 if x else w


def _bitreverse(x, w):
    return int(f"{x:0{w}b}"[::-1], 2)


def _bswap(x, w):
    return int.from_bytes(x.to_bytes(w // 8, "little"), "big")


def _funnel(x, y, s, w, left):
    s %= w
    wide = x << w | y
    return (wide << s >> w if left else wide >> s) & mask(w)


def _divide(op, x, y, w):
    if not y:
        return x if op[1:] == "rem" else 1 if op[0] == "s" and x >> w - 1 else mask(w)
    if op[0] == "u":
        return x // y if op == "udiv" else x % y
    a, b = signed(x, w), signed(y, w)
    q = abs(a) // abs(b) * (1 if (a < 0) == (b < 0) else -1)
    return (q if op == "sdiv" else a - q * b) & mask(w)


def _overflow(op, x, y, n):
    """(does it overflow?, saturated result)"""
    s, kind = op[0] == "s", op[1:4]
    a, b = (signed(x, n), signed(y, n)) if s else (x, y)
    r = a + b if kind == "add" else a - b if kind == "sub" else a * b
    lo, hi = (-(1 << n - 1), (1 << n - 1) - 1) if s else (0, mask(n))
    return not lo <= r <= hi, min(max(r, lo), hi) & mask(n)


def _shift_sat(op, x, y, w):
    r = x << y & mask(w) if y < w else 0
    if (r >> y if y < w else 0) == x if op[0] == "u" else signed(r, w) >> min(y, w - 1) == signed(x, w):
        return r
    return mask(w) if op[0] == "u" else (1 << w - 1) - (0 if x >> w - 1 else 1)


def _crc32c(x, y, n):
    t = verify.crc32c_table()
    for lo in range(0, n, 8):
        i = 4 * ((x ^ y >> lo) & 255)
        x = int.from_bytes(t[i:i + 4], "little") ^ x >> 8
    return x


HELPERS = {"_ctz": _ctz, "_bitreverse": _bitreverse, "_bswap": _bswap, "_funnel": _funnel, "_divide": _divide, "_overflow": _overflow,
           "_shift_sat": _shift_sat, "_crc32c": _crc32c, "min": min, "max": max, "abs": abs}


def _expression(op, w, a, widths, flags):
    """Python source for one operator. `a` are names or literals of the operands."""
    m, x, y = hex(mask(w)), a[0], a[1] if len(a) > 1 else None
    n = widths[0]
    high = hex(1 << n - 1)
    if op in ("add", "gep") or op == "or" and "disjoint" in flags:
        return f"{x} + {y} & {m}"
    if op in ("sub", "mul"):
        return f"{x} {'-' if op == 'sub' else '*'} {y} & {m}"
    if op in ("and", "or", "xor"):
        return f"{x} {dict(zip(('and', 'or', 'xor'), '&|^'))[op]} {y}"
    if op == "not":
        return f"{x} ^ {m}"
    if op in ("freeze", "zext"):
        return x
    if op == "trunc":
        return f"{x} & {m}"
    if op == "sext":
        return f"({x} ^ {high}) - {high} & {m}"
    if op == "ite":
        return f"{y} if {x} else {a[2]}"
    if op in ("eq", "ne", "ult", "ule", "ugt", "uge", "slt", "sle", "sgt", "sge"):
        sign = {"eq": "==", "ne": "!=", "lt": "<", "le": "<=", "gt": ">", "ge": ">="}[op if len(op) == 2 else op[1:]]
        return f"({x} ^ {high}) {sign} ({y} ^ {high})" if op[0] == "s" else f"{x} {sign} {y}"
    if op in ("umin", "umax"):
        return f"min({x}, {y})" if op == "umin" else f"max({x}, {y})"
    if op in ("smin", "smax"):
        return f"min({x} ^ {high}, {y} ^ {high}) ^ {high}" if op == "smin" else f"max({x} ^ {high}, {y} ^ {high}) ^ {high}"
    if op in ("shl", "lshr"):
        return f"({x} << {y} & {m} if {y} < {w} else 0)" if op == "shl" else f"({x} >> {y} if {y} < {w} else 0)"
    if op == "ashr":
        return f"(({x} ^ {high}) - {high} >> min({y}, {w - 1})) & {m}"
    if op in ("udiv", "urem", "sdiv", "srem"):
        return f"_divide({op!r}, {x}, {y}, {w})"
    if op == "abs":
        return f"(-{x} & {m} if {x} & {high} else {x})"
    if op == "ctpop":
        return f"int({x}).bit_count() & {m}"
    if op in ("ctlz", "cttz"):
        return f"{n} - int({x}).bit_length() & {m}" if op == "ctlz" else f"_ctz({x}, {n}) & {m}"
    if op in ("bswap", "bitreverse"):
        return f"_{op}({x}, {n})"
    if op in ("fshl", "fshr"):
        return f"_funnel({x}, {y}, {a[2]}, {w}, {op == 'fshl'})"
    if op in ("ushl_sat", "sshl_sat"):
        return f"_shift_sat({op!r}, {x}, {y}, {w})"
    if op == "crc32c":
        return f"_crc32c({x}, {y}, {widths[1]})"
    if op.endswith("_ov") or op.endswith("_sat"):
        return f"_overflow({op!r}, {x}, {y}, {n})[{int(op.endswith('_sat'))}]"
    raise ValueError(f"operator {op}")


def _no_poison(op, w, a, widths, flags):
    """Python source: the flags on this node do not produce poison (`verify.Builder.no_poison`)."""
    x, y = a[0], a[1] if len(a) > 1 else None
    m, high, out = mask(w), 1 << w - 1, []
    for f in flags:
        if op == "gep":
            s = f"({x} + {y} & {m})"
            out.append(f"{x} <= {s}" if f == "nuw" else f"({s} < {x} if {y} & {high} else {x} <= {s})")
        elif op in ("add", "sub", "mul") and f in ("nuw", "nsw"):
            out.append(f"not _overflow({('u' if f == 'nuw' else 's') + op!r}, {x}, {y}, {w})[0]")
        elif op == "shl" and f in ("nuw", "nsw"):
            out.append(f"({y} >= {w} or " + (f"{x} << {y} <= {m})" if f == "nuw" else f"-{high} <= ({x} ^ {high}) - {high} << {y} < {high})"))
        elif op == "or" and f == "disjoint":
            out.append(f"not {x} & {y}")
        elif op == "zext" and f == "nneg":
            out.append(f"not {x} & {1 << widths[0] - 1}")
        elif op == "trunc" and f in ("nuw", "nsw"):
            out.append(f"{x} <= {m}" if f == "nuw" else f"((({x} & {m}) ^ {high}) - {high} & {mask(widths[0])}) == {x}")
    return " and ".join(f"({t})" for t in out) or "True"


# -- programs ------------------------------------------------------------------------------------

class Program:
    """Values of some nodes of a contract as a function of its atoms: the values that come from outside
    (`arg`, `livein`, addresses), the turn number, carried values, and whatever is read from memory or
    comes back from a nested loop. A constant table is not an atom, its contents are known.

    `run(rows)` takes one tuple of integers per run, in the order of `atoms`, and returns one tuple per run
    in the order of `roots`. A carried value the contract calls affine is computed from the turn number if
    `affine` is set. `given` makes atoms of inner nodes: the program is then a function of those."""

    def __init__(self, contract, roots, affine=True, given=()):
        self.c, self.nodes, self.roots = contract, contract["body"]["nodes"], list(roots)
        self.atoms, self.index, self.lines, self.names = [], {}, [], {}
        self.constants = dict(HELPERS)
        self.phis = contract["body"].get("phis", ())
        self.affine, self.given = affine, set(given)
        for r in self.roots:
            self._visit(r)
        self.source = self._source([self.names[r] for r in self.roots])
        exec(compile(self.source, "<region>", "exec"), self.constants)
        self.run = self.constants["program"]

    def _source(self, out):
        names = "".join(f"a{i}, " for i in range(len(self.atoms)))
        body = "".join(f"        {s}\n" for s in self.lines)
        return (f"def program(rows):\n    out = []\n    for {names or '_'} in rows:\n{body}        out.append(({''.join(f'+{o}, ' for o in out)}))\n    return out\n")

    def atom(self, kind, x, w):
        key = kind, x
        if key not in self.index:
            self.index[key] = len(self.atoms)
            self.atoms.append((kind, x, w))
        return f"a{self.index[key]}"

    def _below(self, i):
        """What node i is computed from: nodes, or None for an atom."""
        n = self.nodes[i]
        op, x = n["op"], n.get("x")
        if i in self.given:
            return None
        if "a" in n:
            return n["a"]
        if op == "livein" and self.c["live_ins"][x]["def"] is not None:
            return [self.c["live_ins"][x]["def"]]
        if op == "phi" and self.affine and self.phis[x]["affine"]:
            return [self.phis[x]["affine"]["start"], self.phis[x]["affine"]["step"]]
        if op == "load" and self.c["footprint"]["ranges"][x]["kind"] == "lut" and self.c["globals"][self.c["effects"][x]["global"]]["bytes"] is not None:
            return [self.c["effects"][x]["object_offset"]]
        return None

    def _visit(self, i):
        stack = [i]
        while stack:
            j = stack[-1]
            if j in self.names:
                stack.pop()
                continue
            below = self._below(j)
            todo = [k for k in below or () if k not in self.names]
            if todo:
                stack += todo
                continue
            stack.pop()
            self.names[j] = self._emit(j, below)

    def _emit(self, j, below):
        n = self.nodes[j]
        op, w, x = n["op"], n["w"], n.get("x")
        if below is None:
            if j in self.given:
                return self.atom("node", j, w)
            return hex(int(n["v"])) if op == "const" else self.atom("K" if op == "iter" else op, x or 0, w)
        a = [self.names[k] for k in below]
        if op == "livein":
            return a[0]
        if op == "phi":
            code = f"{a[0]} + {a[1]} * {self.atom('K', 0, 64)} & {hex(mask(w))}"
        elif op == "load":
            size, table = self.c["effects"][x]["bytes"], f"T{self.c['effects'][x]['global']}"
            self.constants[table] = bytes.fromhex(self.c["globals"][self.c["effects"][x]["global"]]["bytes"])
            code = f"_table({table}, {size}, {a[0]})"
            self.constants["_table"] = verify.table_value
        else:
            code = _expression(op, w, a, [self.nodes[k]["w"] for k in n["a"]], n.get("f", ()))
        self.lines.append(f"n{j} = {code}")
        return f"n{j}"

    def add_condition(self, pairs, truths, more=()):
        """One more output, last: do the facts (node, guard) and the conditions `truths` hold? And `more`: nodes, and
        how a test on their values is written."""
        tests = []
        for n, g, flags in pairs:
            for k in (n, g):
                self._visit(k)
            x = self.nodes[n]
            if flags:
                self_args = x["a"]
                for k in self_args:
                    self._visit(k)
                test = _no_poison(x["op"], x["w"], [self.names[k] for k in self_args], [self.nodes[k]["w"] for k in self_args], x.get("f", ()))
            else:
                test = self.names[n]
            if test != "True":
                tests.append(f"({test} or not {self.names[g]})")
        for n in truths:
            self._visit(n)
            tests.append(self.names[n])
        for some, write in more:
            for n in some:
                self._visit(n)
            tests.append(f"({write(*(self.names[n] for n in some))})")
        self.lines.append("ok = " + (" and ".join(tests) or "True"))
        self.source = self._source([self.names[r] for r in self.roots] + ["ok"])
        exec(compile(self.source, "<region>", "exec"), self.constants)
        self.run = self.constants["program"]


def interesting(rng, w, j):
    """The j-th value to try for w bits: the curated ones first, then random ones of all sizes."""
    m = mask(w)
    curated = (0, m, int("5a" * 32, 16) & m, int.from_bytes(BYTES[1:33], "little") & m, 1, 1 << w - 1, m >> 1, 0x0101010101010101 & m, 0x80 & m, 0xFF & m)
    if j < len(curated):
        return curated[j]
    return rng.getrandbits(w) >> rng.choice((0, 0, 0, w // 2, max(0, w - 8), max(0, w - 3)))


COMPARE = {"eq": "ne", "ne": "eq", "ult": "uge", "uge": "ult", "ule": "ugt", "ugt": "ule", "slt": "sge", "sge": "slt", "sle": "sgt", "sgt": "sle"}  # and the opposite
MIRROR = {f"{s}{a}": f"{s}{b}" for s in "us" for a, b in (("lt", "gt"), ("gt", "lt"), ("le", "ge"), ("ge", "le"))}


class Turn:
    """One turn of a loop, or a whole function without loops, on made-up atoms. `rows` are inputs that meet
    every condition the contract states. There can be none: then nothing is known, and nothing is refused."""

    def __init__(self, contract, roots, samples=24, seed=7):
        self.c, self.loop = contract, contract["kind"] == "loop"
        self.program = p = Program(contract, roots)
        body = contract["body"]
        flagged = [(n, g, True) for n, g in body["no_poison_facts"]] + [(n, g, False) for n, g in body["assumes"]]
        conditions = list(body["entry_conditions"])
        fn = contract.get("function", {})
        if self.loop and fn.get("complete") and fn["enter"] is not None:
            conditions.append(fn["enter"])
        p.add_condition(flagged, conditions, self._promises())
        if self.loop:
            p.atom("K", 0, 64)
            conditions = [(n, True) for n in conditions] + [(("K", x["count"]), True) for x in contract["trip"]["counted_exits"] if x["requires"] is None]
        else:
            conditions = [(n, True) for n in conditions]
        self.repairs = [r for c in conditions for r in self._repairs(*c)]
        p.source = p._source([p.names[r] for r in p.roots] + ["ok"])  # with the atoms added since
        exec(compile(p.source, "<region>", "exec"), p.constants)
        p.run = p.constants["program"]
        self.facts, self.hints, self.twins = self._facts(), {}, []
        self._constants()
        self.rows = self._choose(samples, random.Random(seed))

    def _promises(self):
        """Everything else the checker takes for granted (`Region.entry_hypotheses`, and what is known about a memory
        comparison, a search and a copy of separate blocks), as (nodes, test)."""
        nodes, out = self.c["body"]["nodes"], []

        def within(n, lo, hi):
            m = mask(nodes[n]["w"])
            out.append(((n,), lambda x: f"({x} - {lo} & {m}) < {hi - lo & m}"))
        args = self.c.get("args") or self.c.get("function", {}).get("args", ())
        for n, x in enumerate(nodes):
            if x["op"] == "arg" and x["x"] < len(args):
                a = args[x["x"]]
                if "range" in a:
                    within(n, *map(int, a["range"]))
                if a.get("nonnull"):
                    out.append(((n,), lambda x: x))
        for v in self.c.get("live_ins", ()):
            if "range" in v:
                within(v["node"], *map(int, v["range"]))
        for e in self.c["effects"]:
            m = mask(64)
            if e["kind"] == "mem_compare":
                out.append(((e["guard"], e["value"], e["lhs"], e["rhs"], e["len"]), lambda g, v, p, q, n: f"not {g} or not {v} or {p} != {q} and {n}"))
            elif e["kind"] == "mem_find":
                out.append(((e["guard"], e["value"], e["ptr"], e["len"]), lambda g, v, p, n: f"not {g} or not {v} or ({v} - {p} & {m}) < {n}"))
            elif e["kind"] == "bulk_copy_disjoint":
                out.append(((e["guard"], e["dst"], e["src"], e["len"]), lambda g, p, q, n: f"not {g} or {p} == {q} or {n} <= ({p} - {q} & {m}) and {n} <= ({q} - {p} & {m})"))
        return out

    def _facts(self):
        """Ranges the contract gives for single atoms."""
        out, nodes = {}, self.c["body"]["nodes"]
        for kind, vs in (("arg", self.c.get("args") or self.c.get("function", {}).get("args", ())), ("livein", self.c.get("live_ins", ()))):
            for i, v in enumerate(vs):
                if "range" in v or v.get("nonnull"):
                    fact = [int(x) for x in v.get("range", (1, 0))]
                    out[kind, i] = fact
                    if v.get("def") is not None and "a" not in nodes[v["def"]]:  # the same value under another name
                        out.setdefault((nodes[v["def"]]["op"], nodes[v["def"]].get("x")), fact)
        return out

    def _constants(self):
        """Values that decide a comparison of one atom with a constant, and pairs of atoms that are compared."""
        nodes = self.c["body"]["nodes"]

        def peel(i, v):
            """(atom, value) such that node i is v when the atom has the value, for the simplest expressions."""
            while True:
                n = nodes[i]
                op, a, m = n["op"], n.get("a"), mask(n["w"])
                if a is None:
                    return None if op == "const" else ("K" if op == "iter" else op, n.get("x", 0)), v & m
                other = [k for k in a[1:] if nodes[k]["op"] == "const"]
                if op in ("zext", "sext", "trunc", "freeze") or op == "and" and other:
                    i = a[0]
                elif op in ("add", "gep", "sub", "xor") and other:
                    c = int(nodes[other[0]]["v"])
                    i, v = a[0], v ^ c if op == "xor" else v + c if op == "sub" else v - c
                elif op == "mul" and other and int(nodes[other[0]]["v"]):
                    i, v = a[0], v // int(nodes[other[0]]["v"])
                else:
                    return None, 0
        for i in list(self.program.names):
            n = nodes[i]
            if n["op"] not in COMPARE:
                continue
            (x, y), known = n["a"], self.program.index
            for p, q in ((x, y), (y, x)):
                if nodes[q]["op"] == "const":
                    atom, v = peel(p, int(nodes[q]["v"]))
                    if atom in known:
                        self.hints.setdefault(atom, set()).add(v)
            a, b = (peel(k, 0)[0] for k in (x, y))
            if a in known and b in known and a != b:
                self.twins.append((known[a], known[b]))
        self.hints = {k: sorted(v) for k, v in self.hints.items()}

    def _repairs(self, n, truth):
        """A condition such as x + 3 < y or x == 7 is rarely met by chance, but easily by solving for x.
        Yields (how, program for both sides, atom to solve for)."""
        nodes = self.c["body"]["nodes"]
        if type(n) is tuple:  # K <= count
            yield "le", Program(self.c, [n[1]]), None
            return
        x = nodes[n]
        op, a = x["op"], x.get("a", ())
        if op == "not":
            yield from self._repairs(a[0], not truth)
        elif x["w"] == 1 and op == ("and" if truth else "or"):
            yield from self._repairs(a[0], truth)
            yield from self._repairs(a[1], truth)
        elif x["w"] == 1 and op == ("or" if truth else "and"):
            yield from self._repairs(a[1], truth)
        elif op in COMPARE:
            how = op if truth else COMPARE[op]
            for side in (0, 1):
                mine = {k for k in support(self.c, a[side]) if k[0] != "global"}
                p = Program(self.c, [a[side], a[1 - side]])
                for atom in sorted(mine - support(self.c, a[1 - side])):
                    if p.atoms[p.index[atom]][2] == nodes[a[side]]["w"]:
                        self.program.atom(*p.atoms[p.index[atom]])
                        yield how if side == 0 else MIRROR.get(how, how), p, atom
                        return

    def _repair(self, row, where, rng):
        for how, p, atom in self.repairs:
            at = [row[where[a[:2]]] if a[:2] in where else 5 for a in p.atoms]
            if atom is None:
                row[where["K", 0]] = min(row[where["K", 0]], p.run([at])[0][0])
                continue
            x, y = p.run([at])[0]
            i, w = p.index[atom], p.atoms[p.index[atom]][2]
            high = 1 << w - 1 if how[0] == "s" else 0  # signed order is unsigned order with the top bit flipped
            kind, u = how.lstrip("us") if len(how) == 3 else how, y ^ high
            small = rng.choice((0, 1, 2, rng.randrange(40), rng.getrandbits(w)))
            want = y if kind == "eq" else y + 1 + small if kind == "ne" else None
            if want is None:
                low, top = {"lt": (0, u - 1), "le": (0, u), "gt": (u + 1, mask(w)), "ge": (u, mask(w))}[kind]
                want = (low + small % (top - low + 1) if low <= top else u) ^ high
            for sign in (1, -1):  # the atom may stand there negated
                tried = list(at)
                tried[i] = at[i] + sign * (want - x) & mask(w)
                if p.run([tried])[0][0] == want & mask(w):
                    row[where[atom]] = tried[i]
                    break

    def _choose(self, samples, rng):
        atoms, good, tries = self.program.atoms, [], 0
        where = {(k, x): i for i, (k, x, _) in enumerate(atoms)}
        words = [i for i, (k, _, w) in enumerate(atoms) if k in VOLATILE and 8 <= w <= 64][:40]
        while len(good) < samples and tries < 10:
            rows = []
            for j in range(samples):
                same = j if j < 10 and tries == 0 else None  # first a few runs with one pattern everywhere
                row = [self._value(rng, a, 10 + rng.randrange(20) if same is None else same, tries) for a in atoms]
                for a, b in self.twins if same is None else ():
                    if rng.random() < 0.3:
                        row[b] = row[a] & mask(atoms[b][2])
                if len(words) > 1 and same is None and rng.random() < 0.3:  # carries that run through a whole word
                    a, b = rng.sample(words, 2)
                    row[b] = (row[a] ^ rng.choice((0, mask(64)))) & mask(atoms[b][2])
                for _ in range(2 if self.repairs else 0):
                    self._repair(row, where, rng)
                rows.append(tuple(row))
            good += [row for row, out in zip(rows, self.program.run(rows)) if out[-1]]
            tries += 1
        return good[:samples]

    def _value(self, rng, atom, j, tries):
        kind, x, w = atom
        if kind == "K":
            return j % 7
        if (kind, x) in self.hints and rng.random() < 0.6:
            return rng.choice(self.hints[kind, x]) + rng.choice((0, 0, 0, 1, -1)) & mask(w)
        if (kind, x) in self.facts:
            lo, hi = self.facts[kind, x]
            return (lo + rng.randrange((hi - lo) & mask(w) or 1)) & mask(w)
        if kind == "global" or w == 64 and kind in ("arg", "livein", "opaque") and j >= 10 and rng.random() < (0.5 if tries % 2 else 0.2):
            return rng.randrange(1, 1 << 30) << 16  # looks like an address
        if tries % 2 and w == 64 and kind in ("arg", "livein", "opaque", "oload"):
            return rng.randrange(40)  # looks like a length
        return interesting(rng, w, j)

    def outputs(self, rows):
        return self.program.run(rows)


def support(contract, node, affine=True):
    """Atoms below a node, as (kind, index), by the graph alone."""
    nodes, seen, out, stack = contract["body"]["nodes"], set(), set(), [node]
    phis = contract["body"].get("phis", ())
    while stack:
        i = stack.pop()
        if i in seen:
            continue
        seen.add(i)
        n = nodes[i]
        op, x = n["op"], n.get("x")
        if "a" in n:
            stack += n["a"]
        elif op == "livein" and contract["live_ins"][x]["def"] is not None:
            stack.append(contract["live_ins"][x]["def"])
        elif op == "phi" and affine and phis[x]["affine"]:
            out.add(("K", 0))
            stack += [phis[x]["affine"]["start"], phis[x]["affine"]["step"]]
        elif op == "load" and contract["footprint"]["ranges"][x]["kind"] == "lut":
            stack.append(contract["effects"][x]["object_offset"])
        elif op != "const":
            out.add(("K" if op == "iter" else op, x or 0))
    return out


# -- signatures ----------------------------------------------------------------------------------

def _function_facts(f, widths):
    """Properties of an integer function of 1 to 3 arguments that hold on every sample tried."""
    rng, out = random.Random(11), []
    one = widths[0]
    points = [tuple(interesting(rng, w, rng.randrange(24)) for w in widths) for _ in range(20)]
    pairs = [(rng.choice(points), rng.choice(points)) for _ in range(20)]
    zero = tuple(0 for _ in widths)
    f0 = f([zero])[0]
    xors = f([tuple(x ^ y for x, y in zip(p, q)) for p, q in pairs])
    at = dict(zip(points, f(points)))
    if all(z == at[p] ^ at[q] ^ f0 for z, (p, q) in zip(xors, pairs)):
        out.append("linear over GF(2)")
    if len(set(at.values())) == 1 and set(xors) == {f0}:
        return ["constant"]
    if len(widths) == 2 and widths[0] == widths[1] and f([(q, p) for p, q in points]) == [at[p] for p in points]:
        out.append("symmetric")
    if len(widths) == 1 and one <= 8:
        values = f([(i,) for i in range(1 << one)])
        out.append("one to one" if len(set(values)) == len(values) else f"{len(set(values))} values")
    return out


def signature(region):
    """Facts read off the contract, and properties of its outputs that no sample contradicts."""
    c = region.contract
    out = {"region": region.id, "kind": region.kind, "complete": region.complete, "guarded": region.guarded, "llvm": region.llvm}
    if not region.usable:
        return dict(out, declined=region.declined)
    nodes, effects = c["body"]["nodes"], c["effects"]
    ranges = c["footprint"]["ranges"]
    memory = {}
    for e, r in zip(effects, ranges):
        what = f"{e['kind']} {r['kind']}" + (f" {r['stride_bytes']:+d}" if r.get("stride_bytes") else "")
        memory[what] = memory.get(what, 0) + 1
    out.update(memory=memory, writes=any(schema.writes(e) for e in effects), panics=len(region.panics), exits=len(c["exits"]))
    carried = [i for i, p in enumerate(c["body"].get("phis", ())) if not p["affine"]]
    out["pure"] = not effects or all(r["kind"] == "lut" for r in ranges)
    roots = [("state", i, c["body"]["phis"][i]["next"]) for i in carried]
    roots += [("store", i, e["value"]) for i, e in enumerate(effects) if e["kind"] == "store"]
    roots += [("exit", i, x["cond"]) for i, x in enumerate(c["exits"])]
    roots += [("result", j, n) for i in c.get("returns", ()) for j, n in enumerate(c["exits"][i]["values"])]
    out["carried"], out["outputs"] = len(carried), []
    for kind, i, n in roots:
        atoms = support(c, n)
        fact = {"what": kind, "index": i, "bits": nodes[n]["w"], "from": sorted(f"{k}{x}" for k, x in atoms if k not in ("global",))}
        fact["shape"] = ("carried" if ("phi", i) in atoms and kind == "state" else "fresh" if any(k in VOLATILE for k, _ in atoms) else "fixed on entry" if atoms <= {("K", 0)} or
                         not any(k == "phi" for k, _ in atoms) else "from carried values")
        p = Program(c, [n])
        if 0 < len(p.atoms) <= 3:
            fact["seems"] = _function_facts(lambda rows, p=p: [r[0] for r in p.run(rows)], [w for _, _, w in p.atoms])
        out["outputs"].append(fact)
    return out


def main(paths):
    for path in paths:
        for r in regions.load(path):
            s = signature(r)
            print(r.name[:90], r.metadata.get("source", r.metadata["header"]), {k: v for k, v in s.items() if k not in ("region", "outputs")})
            for x in s.get("outputs", ()):
                print("   ", x)


if __name__ == "__main__":
    main(sys.argv[1:])

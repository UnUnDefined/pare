"""Reads the text of LLVM IR, as `opt -S` writes it, into plain Python. For ir_refine.py. Knows nothing about Pare.

    m = Module(text);  f = m.functions["name"];  f.blocks["label"] -> [Inst]

An instruction that is not understood becomes one with op "?", and only whoever has to execute it complains.
"""
import re
import struct
from typing import NamedTuple

TOKEN = re.compile(r"""\s*(?:(c?"(?:[^"\\]|\\.)*")|([%@!$](?:"(?:[^"\\]|\\.)*"|[-\w.$]+))|(\#\w+)|(-?0x[HKLMR]?[0-9A-Fa-f]+|-?\d+(?:\.\d*(?:[eE][-+]?\d+)?)?)|([\w.]+)|(\.\.\.|[^\s]))""")


class Unsupported(Exception):
    pass


def need(ok, why):
    if not ok:
        raise Unsupported(why)


def tokens(s):
    return ["".join(m) for m in TOKEN.findall(s)]


# Types: ("int", w), ("ptr",), ("float", w), ("vec", n, type), ("arr", n, type), ("struct", (types), packed), ("void",), ("other", name)
PTR, VOID = ("ptr",), ("void",)
FLOATS = {"half": 16, "bfloat": 16, "float": 32, "double": 64}
CASTS = ("zext", "sext", "trunc", "ptrtoint", "inttoptr", "bitcast", "ptrtoaddr", "fptoui", "fptosi", "uitofp", "sitofp", "fptrunc", "fpext")
BINARY = ("add", "sub", "mul", "udiv", "sdiv", "urem", "srem", "shl", "lshr", "ashr", "and", "or", "xor", "fadd", "fsub", "fmul", "fdiv", "frem")
ONLY_READS = "only reads"  # what a function with memory(read) or less does
FLAGS = {"nuw", "nsw", "nusw", "exact", "disjoint", "nneg", "samesign", "inbounds", "fast", "nnan", "ninf", "nsz", "arcp", "contract", "afn", "reassoc", "tail", "musttail", "notail", "volatile", "atomic", "inrange"}
CC = {"fastcc", "coldcc", "ccc", "tailcc", "swiftcc", "preserve_mostcc", "preserve_allcc", "preserve_nonecc", "cold_cc"}


def width(t):
    if t[0] in ("int", "float"):
        return t[1]
    need(t[0] == "ptr", f"the width of {t}")
    return 64


def align_of(t):
    if t[0] in ("arr", "vec"):
        return align_of(t[2]) if t[0] == "arr" else size_of(t)
    if t[0] == "struct":
        return 1 if t[2] else max([align_of(x) for x in t[1]] or [1])
    n = (width(t) + 7) // 8
    return min(1 << (n - 1).bit_length(), 16)


def size_of(t):
    """Bytes from one element of an array to the next."""
    if t[0] == "vec":
        return (t[1] * width(t[2]) + 7) // 8
    if t[0] == "arr":
        return t[1] * size_of(t[2])
    if t[0] == "struct":
        end = offsets(t)[-1]
        return -(-end // align_of(t)) * align_of(t)
    n = (width(t) + 7) // 8
    return -(-n // align_of(t)) * align_of(t)


def offsets(t):
    out, at = [], 0
    for x in t[1]:
        at = at if t[2] else -(-at // align_of(x)) * align_of(x)
        out.append(at)
        at += size_of(x)
    return out + [at]


def parts(t):
    """[(byte offset, scalar or vector type)] of a value in memory."""
    if t[0] == "struct":
        return [(at + o, x) for at, m in zip(offsets(t), t[1]) for o, x in parts(m)]
    if t[0] == "arr":
        return [(i * size_of(t[2]) + o, x) for i in range(t[1]) for o, x in parts(t[2])]
    return [(0, t)]


class Inst(NamedTuple):
    name: str  # of the result, or ""
    op: str
    type: tuple  # of the result
    args: tuple  # operands: ("local", name), ("const", ...), see Reader.value
    flags: frozenset
    more: dict
    text: str


class Function:
    def __init__(self, name, returns, ret_attrs, params, attrs):
        self.name, self.returns, self.ret_attrs, self.params, self.attrs = name, returns, ret_attrs, params, attrs
        self.blocks, self.entry, self.text = {}, None, []


class Reader:
    """Tokens of one line, taken from the left."""

    def __init__(self, module, s):
        self.m, self.t, self.i = module, tokens(s), 0

    def peek(self, k=0):
        return self.t[self.i + k] if self.i + k < len(self.t) else ""

    def next(self):
        # peek() can signal EOF. Consuming a token must either advance or refuse the line.
        need(self.i < len(self.t), "unexpected end of LLVM IR")
        self.i += 1
        return self.t[self.i - 1]

    def take(self, x):
        if self.peek() == x:
            self.i += 1
            return True
        return False

    def number(self):
        x = self.next()
        try:
            return int(x)
        except ValueError as e:
            raise Unsupported(f"expected a number, got {x!r}") from e

    def expect(self, x):
        got = self.next()
        need(got == x, f"{x!r} expected and not {got!r} in {' '.join(self.t)[:160]}")

    def skip(self):
        """Past one balanced group."""
        depth = 0
        while True:
            x = self.next()
            depth += (x in "([{<") - (x in ")]}>") if len(x) == 1 else 0
            if depth <= 0:
                return

    def type(self):
        x = self.next()
        t = None
        if re.fullmatch(r"i\d+", x):
            t = ("int", int(x[1:]))
        elif x == "ptr":
            if self.peek() == "addrspace":
                raise Unsupported("another address space")
            t = PTR
        elif x in FLOATS:
            t = ("float", FLOATS[x])
        elif x == "void":
            t = VOID
        elif x in ("label", "metadata", "token") or re.fullmatch(r"b\d+|x86_fp80|fp128|x86_amx", x):
            t = ("other", x)
        elif x in ("[", "<") and self.peek() != "{":
            need(self.peek() != "vscale", "a scalable vector")
            n = self.number()
            self.expect("x")
            t = ("arr" if x == "[" else "vec", n, self.type())
            self.expect("]" if x == "[" else ">")
        elif x in ("{", "<"):
            if x == "<":
                self.expect("{")
            ts = []
            while not self.take("}"):
                ts.append(self.type())
                self.take(",")
            if x == "<":
                self.expect(">")
            t = ("struct", tuple(ts), x == "<")
        elif x[:1] == "%" and x in self.m.types:
            t = self.m.types[x]
        need(t is not None, f"type {x!r}")
        return t

    def attributes(self):
        """What stands between a type and a value: noundef, range(...), align 8, ..."""
        out = {}
        while True:
            x = self.peek()
            if x == "range":
                self.next(), self.expect("("), self.type()
                lo = self.number()
                self.expect(",")
                out["range"] = [(lo, self.number())]
                self.expect(")")
            elif x in ("align", "dereferenceable", "dereferenceable_or_null", "captures", "sret", "byval", "memory", "initializes", "allocsize", "nofpclass", "elementtype", "preallocated", "inalloca", "alignstack"):
                self.next()
                if self.peek() == "(":
                    at = self.i
                    self.skip()
                    inside = self.t[at + 1:self.i - 1]
                    out[x] = int(inside[0]) if len(inside) == 1 and inside[0].isdigit() else True
                else:
                    out[x] = self.number()
            elif re.fullmatch(r"[a-z_]+", x) and x not in ("null", "true", "false", "undef", "poison", "zeroinitializer", "splat", "getelementptr", "asm", "none", "dso_local", "dso_local_equivalent", "void", "ptr", "label", "metadata", "token", *FLOATS, "no_cfi", "blockaddress", *CASTS, *BINARY):
                out[self.next()] = True
            elif x[:1] == '"':
                self.next()
                if self.take("="):
                    self.next()
            else:
                return out

    def value(self, t):
        """("local", name) | ("global", name) | ("int", v) | ("undef",) | ("poison",) | ("zero",) | ("list", [(type, value)]) | ("gep", ...) | ("cast", ...) | ("bytes", b)"""
        x = self.next()
        if x[:1] == "%":
            return "local", x
        if x[:1] == "@":
            return "global", x
        if x in ("true", "false"):
            return "int", int(x == "true")
        if x in ("null", "zeroinitializer", "none"):
            return ("zero",)
        if x in ("undef", "poison"):
            return (x,)
        if t[0] == "float":
            return "int", float_bits(x, t[1])
        if re.fullmatch(r"-?\d+", x):
            return "int", int(x)
        if x[:2] == 'c"':
            return "bytes", string(x[2:-1])
        if x == "splat":
            self.expect("(")
            u = self.type()
            v = self.value(u)
            self.expect(")")
            return "list", [(u, v)] * t[1]
        if x in ("[", "{", "<"):
            if x == "<" and self.peek() == "{":
                self.next()
                x = "<{"
            out, end = [], {"[": "]", "{": "}", "<": ">", "<{": "}"}[x]
            while not self.take(end):
                u = self.type()
                out.append((u, self.value(u)))
                self.take(",")
            if x == "<{":
                self.expect(">")
            return "list", out
        if x == "getelementptr":
            flags = self.flags()
            self.expect("(")
            u = self.type()
            self.expect(",")
            ops = self.operands(")")
            return "gep", u, ops, flags
        if x in CASTS:
            self.expect("(")
            u = self.type()
            v = self.value(u)
            self.expect("to")
            w = self.type()
            self.expect(")")
            return "cast", x, u, v, w
        raise Unsupported(f"constant {x!r}")

    def flags(self):
        out = set()
        while self.peek() in FLAGS or self.peek() == "inrange":
            x = self.next()
            if x == "inrange" and self.peek() == "(":
                self.skip()
            out.add(x)
        return frozenset(out)

    def operands(self, end):
        out = []
        while not self.take(end):
            u = self.type()
            a = self.attributes()
            out.append((u, self.value(u), a))
            self.take(",")
        return out

    def metadata(self):
        """!range and what else follows an instruction, after a comma."""
        out = {}
        while self.i < len(self.t):
            x = self.next()
            if x == "align":
                out["align"] = self.number()
            elif x[:1] == "!" and self.peek()[:1] == "!":
                key, at = x[1:].replace("align", "aligned"), self.next()  # of the loaded pointer. "align" is where the load is
                if at == "!":  # written in place: !{}
                    self.skip()
                    out[key] = True
                else:
                    out[key] = self.m.ranges.get(at, True) if key == "range" else self.m.nodes.get(at, True)
        return out


def string(s):
    return bytes(int(m[1], 16) if m[1] else ord(m[2]) for m in re.finditer(r"\\([0-9A-Fa-f]{2})|(.)", s, re.S))


def float_bits(x, w):
    if x.startswith("0x"):
        if x[2:3] in "HR":
            return int(x[3:], 16)
        need(w in (32, 64), "a half in hexadecimal")
        bits = int(x[2:], 16)
        return bits if w == 64 else struct.unpack("<I", struct.pack("<f", struct.unpack("<d", struct.pack("<Q", bits))[0]))[0]
    code = {16: ("<e", "<H"), 32: ("<f", "<I"), 64: ("<d", "<Q")}[w]
    return struct.unpack(code[1], struct.pack(code[0], float(x)))[0]


class Module:
    def __init__(self, text):
        self.types, self.ranges, self.globals, self.functions, self.declared = {}, {}, {}, {}, {}
        self.groups = {}  # attributes #3 = { ... }
        self.nodes = {}  # !3 = !{ ... }, if it mentions no other
        lines = joined(text)
        for x in lines:
            m = re.match(r"(%\S+|%\"[^\"]*\") = type (.*)", x)
            if m and m[2] != "opaque":
                self.types[m[1]] = m[2]
        for name in list(self.types):  # may mention each other
            self._type(name)
        for x in lines:
            m = re.match(r"(!\d+) = !\{((?:i\d+ -?\d+(?:, )?)+)\}", x)
            if m:
                v = [int(k.split()[1]) for k in m[2].split(", ")]
                self.ranges[m[1]] = list(zip(v[::2], v[1::2]))
            m = re.match(r"(!\d+) = !\{([^!]+)\}", x)
            if m:
                self.nodes[m[1]] = m[2]
            m = re.match(r"attributes (#\d+) = \{(.*)\}", x)
            if m:
                text = re.sub(r'"[^"]*"', "", m[2])
                does = re.search(r"\bmemory\(([^)]*)\)", text)
                effects = [x.split() for x in does[1].split(",")] if does else []
                need(all(effects), "empty memory effect")
                self.groups[m[1]] = set(re.findall(r"[a-z]\w*", text))
                if effects and all(words[-1] in ("none", "read") for words in effects):
                    self.groups[m[1]].add(ONLY_READS)
        for x in lines:  # a call may stand before the function that it calls
            if x.startswith(("declare", "define")):
                f = self._head(x)
                self.declared[f.name] = f
        i = 0
        while i < len(lines):
            x = lines[i]
            if x[0] == "@":
                self._global(x)
            elif x.startswith("define"):
                f = self._head(x)
                i += 1
                body = []
                while i < len(lines) and lines[i] != "}":
                    body.append(lines[i])
                    i += 1
                need(i < len(lines), f"{f.name} has no end")
                self._body(f, body)
                self.functions[f.name] = f
            i += 1

    def _type(self, name):
        if isinstance(self.types[name], str):
            text, self.types[name] = self.types[name], ("other", name)
            for other in re.findall(r'%"[^"]*"|%[-\w.$]+', text):
                if other in self.types:
                    self._type(other)
            try:
                self.types[name] = Reader(self, text).type()
            except Unsupported:
                pass

    def _global(self, line):
        m = re.match(r'(@"[^"]*"|@[-\w.$]+) = (.*)', line)
        need(m, f"the global {line[:80]}")
        words = m[2]
        k = re.search(r"(?:^|\s)(global|constant)\s", words)
        if not k:
            return
        g = {"constant": k[1] == "constant", "data": None, "size": None, "external": re.search(r"\b(external|thread_local)\b", words[:k.start() + 1]) is not None}
        self.globals[m[1]] = g
        try:
            r = Reader(self, words[k.end():])
            t = r.type()
            g["size"] = size_of(t)
            if not g["external"]:
                g["data"] = flat(t, r.value(t))
        except (Unsupported, ValueError, struct.error):
            pass

    def _head(self, line):
        r = Reader(self, line)
        r.next()
        attrs = {}
        while True:
            try:
                at = r.i
                t = r.type()
                break
            except Unsupported:
                r.i = at
                attrs.update(r.attributes())
                if r.i == at:
                    need(not r.peek().startswith("@"), f"the type in the head of {line[:80]}")
                    r.next()  # hidden, unnamed_addr and the like
        name = r.next()
        need(name[:1] == "@", f"the head of {line[:80]}")
        r.expect("(")
        params, k = [], 0
        while not r.take(")"):
            if r.take("..."):
                continue
            u = r.type()
            a = r.attributes()
            label = r.next() if r.peek()[:1] == "%" else f"%{k}"
            k += label == f"%{k}"
            params.append((label, u, a))
            r.take(",")
        f = Function(name, t, attrs, params, set(r.t[r.i:]))
        f.unnamed = k
        return f

    def _body(self, f, lines):
        label = f"%{f.unnamed}"
        for x in lines:
            m = re.match(r'("[^"]*"|[-\w.$]+):', x)
            if m:
                label = "%" + m[1]
                f.blocks.setdefault(label, [])
                f.entry = f.entry or label
                continue
            if x.startswith("#dbg"):
                continue
            f.entry = f.entry or label
            f.blocks.setdefault(label, []).append(self._inst(x))
            f.text.append(x)

    def _inst(self, x):
        name, _, rest = x.partition(" = ") if re.match(r'%("[^"]*"|[-\w.$]+) = ', x) else ("", "", x)
        try:
            return self._parse(name, rest, x)
        except (Unsupported, ValueError, IndexError, KeyError) as e:
            return Inst(name, "?", VOID, (), frozenset(), {"why": str(e)}, x)

    def _parse(self, name, rest, text):
        r = Reader(self, rest)
        while r.peek() in ("tail", "musttail", "notail"):
            r.next()
        op = r.next()
        flags = r.flags()
        done = lambda t, args, **more: Inst(name, op, t, tuple(args), flags, {**more, **r.metadata()}, text)  # noqa: E731
        if op in BINARY or op == "fneg":
            t = r.type()
            a = [r.value(t)]
            if op != "fneg":
                r.expect(",")
                a.append(r.value(t))
            return done(t, [(t, v) for v in a])
        if op in ("icmp", "fcmp"):
            how = r.next()
            t = r.type()
            a = r.value(t)
            r.expect(",")
            return done(("vec", t[1], ("int", 1)) if t[0] == "vec" else ("int", 1), [(t, a), (t, r.value(t))], how=how)
        if op in CASTS:
            t = r.type()
            v = r.value(t)
            r.expect("to")
            return done(r.type(), [(t, v)])
        if op == "freeze":
            t = r.type()
            return done(t, [(t, r.value(t))])
        if op in ("select", "extractelement", "insertelement", "shufflevector"):
            a = []
            while True:
                t = r.type()
                a.append((t, r.value(t)))
                if len(a) == (2 if op == "extractelement" else 3):
                    break
                r.expect(",")
            result = {"select": lambda: a[1][0], "extractelement": lambda: a[0][0][2], "insertelement": lambda: a[0][0], "shufflevector": lambda: ("vec", a[2][0][1], a[0][0][2])}[op]()
            return done(result, a)
        if op == "phi":
            t, ways = r.type(), {}
            while r.take("["):
                v = r.value(t)
                r.expect(",")
                ways[r.next()] = v
                r.expect("]")
                if not (r.peek() == "," and r.peek(1) == "["):
                    break
                r.next()
            return done(t, [], ways=ways)
        if op == "load":
            t = r.type()
            r.expect(",")
            u = r.type()
            return done(t, [(u, r.value(u))])
        if op in ("atomicrmw", "cmpxchg"):  # only its type, nobody can execute it
            while r.peek() in ("weak", "volatile") or op == "atomicrmw" and r.peek() != "ptr":
                r.next()
            need(r.type() == PTR, "an address")
            v = r.value(PTR)
            r.expect(",")
            t = r.type()
            return done(("struct", (t, ("int", 1)), False) if op == "cmpxchg" else t, [(PTR, v), (t, r.value(t))])
        if op == "store":
            t = r.type()
            v = r.value(t)
            r.expect(",")
            u = r.type()
            return done(VOID, [(t, v), (u, r.value(u))])
        if op == "getelementptr":
            t = r.type()
            a = []
            while r.peek() == "," and r.peek(1)[:1] != "!":
                r.next()
                u = r.type()
                a.append((u, r.value(u)))
            return done(PTR if all(u[0] != "vec" for u, _ in a) else ("other", "vector of pointers"), a, element=t)
        if op == "extractvalue":
            t = r.type()
            v, path, u = r.value(t), [], t
            while r.peek() == "," and r.peek(1).isdigit():
                r.next()
                path.append(r.number())
                u = u[1][path[-1]] if u[0] == "struct" else u[2]
            return done(u, [(t, v)], path=path)
        if op == "insertvalue":
            t = r.type()
            v = r.value(t)
            r.expect(",")
            u = r.type()
            w, path = r.value(u), []
            while r.peek() == "," and r.peek(1).isdigit():
                r.next()
                path.append(r.number())
            return done(t, [(t, v), (u, w)], path=path)
        if op == "alloca":
            t = r.type()
            need(not (r.peek() == "," and r.peek(1)[:1] == "i"), "an alloca of variable size")
            return done(PTR, [], element=t)
        if op == "br":
            if r.take("label"):
                return done(VOID, [], to=[r.next()])
            t = r.type()
            v, to = r.value(t), []
            while r.take(","):
                if not r.take("label"):
                    r.i -= 1
                    break
                to.append(r.next())
            return done(VOID, [(t, v)], to=to)
        if op == "switch":
            t = r.type()
            v = r.value(t)
            r.expect(","), r.expect("label")
            other = r.next()
            r.expect("[")
            cases = []
            while not r.take("]"):
                r.type()
                k = r.value(t)[1]
                r.expect(","), r.expect("label")
                cases.append((k, r.next()))
            return done(VOID, [(t, v)], other=other, cases=cases)
        if op == "ret":
            if r.take("void"):
                return done(VOID, [])
            t = r.type()
            return done(VOID, [(t, r.value(t))])
        if op in ("unreachable", "resume", "landingpad", "fence"):
            if op == "landingpad":
                return Inst(name, op, r.type(), (), flags, {}, text)
            return Inst(name, op, VOID, (), flags, {}, text)
        if op in ("call", "invoke"):
            while r.peek() in CC or r.peek() in FLAGS or r.peek() == "cc":
                x = r.next()
                if x == "cc":
                    r.next()
            attrs = r.attributes()
            t = r.type()
            if r.peek() == "(":  # the whole type of the function
                r.skip()
            need(r.peek() != "asm", "inline assembly")
            v = r.next()
            need(v[:1] in "@%", f"a call of {v!r}")
            r.expect("(")
            a, metadata = [], False
            while not r.take(")"):
                u = r.type()
                b = r.attributes()
                if u == ("other", "metadata"):
                    metadata = True
                    depth = 0
                    while depth or r.peek() not in (",", ")"):
                        x = r.next()
                        depth += (x == "(") - (x == ")")
                else:
                    a.append((u, r.value(u), b))
                r.take(",")
            groups, to, bundles = [], [], []
            while r.i < len(r.t) and r.peek() != ",":
                x = r.next()
                if x[:1] == "#":
                    groups.append(x)
                elif x in ("to", "unwind"):
                    r.expect("label")
                    to.append(r.next())
                elif x == "[":
                    r.i -= 1
                    at = r.i
                    r.skip()
                    bundles = r.t[at:r.i]
            known = self.declared.get(v)
            words = set(r.t).union(known.attrs if known else (), *(self.groups.get(g, ()) for g in {*groups, *(known.attrs if known else ())}))
            nounwind, noreturn, willreturn = (w in words for w in ("nounwind", "noreturn", "willreturn"))
            said = [{}] * len(a) if known is None else [x[2] for x in known.params] + [{}] * len(a)  # the declaration speaks too
            attrs = {**known.ret_attrs, **attrs} if known is not None else attrs
            return done(t, [x[:2] for x in a], callee=v, reads=ONLY_READS in words, ret=attrs, params=[{**d, **x[2]} for d, x in zip(said, a)], to=to, nounwind=nounwind, noreturn=noreturn, willreturn=willreturn, metadata=metadata, bundles=bundles)
        raise Unsupported(f"instruction {op}")


def meaning(i):
    """What an instruction says without the numbers of its metadata, to compare two of them. The whole text if not all of it is in the fields."""
    if i.more.get("callee") == "@llvm.experimental.noalias.scope.decl":
        return i._replace(text="")
    all_read = i.op not in ("?", "atomicrmw", "cmpxchg", "fence", "landingpad") and not i.flags & {"atomic", "volatile"} and not i.more.get("bundles") and not i.more.get("metadata")
    return i._replace(text="" if all_read else i.text)


def flat(t, v):
    """The bytes of a constant, or an exception: addresses have no bytes here."""
    if t[0] in ("int", "float"):
        need(v[0] in ("int", "zero"), "not a number")
        return (v[1] % (1 << t[1]) if v[0] == "int" else 0).to_bytes(size_of(t), "little")
    if v[0] == "zero":
        return bytes(size_of(t))
    if v[0] == "bytes":
        return v[1]
    need(v[0] == "list" and t[0] in ("arr", "struct"), "a constant without bytes")
    if t[0] == "arr":
        return b"".join(flat(u, x) for u, x in v[1])
    out = bytearray(size_of(t))
    for at, (u, x) in zip(offsets(t), v[1]):
        b = flat(u, x)
        out[at:at + len(b)] = b
    return bytes(out)


def joined(text):
    """Lines without comments and indentation. An instruction on several lines becomes one."""
    out = []
    for x in text.splitlines():
        x = re.sub(r'^((?:[^";]|"(?:[^"\\]|\\.)*")*);.*$', r"\1", x).strip()
        if not x:
            continue
        if out and (out[-1].startswith("switch") and "]" not in out[-1] or re.match(r"(%\S+ = )?(\w+ )?invoke ", out[-1]) and " unwind label" not in out[-1] or
                    re.match(r"%\S+ = landingpad", out[-1]) and re.match(r"(cleanup|catch|filter)\b", x)):
            out[-1] += " " + x
        else:
            out.append(x)
    return out

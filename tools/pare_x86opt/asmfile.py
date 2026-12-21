"""The assembly that llc prints, as lines an optimizer can edit without disturbing the rest.

Nothing here is target specific: labels, directives and sections are GNU assembler
syntax, and an instruction line is whatever is neither. Edits keep every line in
place (a removed instruction becomes a comment), so directives never move
relative to the instructions that survive.
"""

from dataclasses import dataclass, field
import re

LABEL = re.compile(r'^("(?:[^"\\]|\\.)*"|[A-Za-z_.$][\w.$@]*):\s*(?:#.*)?$')
DATA = {".byte", ".short", ".word", ".long", ".quad", ".int", ".ascii", ".asciz", ".string",
        ".zero", ".fill", ".space", ".skip", ".sleb128", ".uleb128", ".value", ".octa"}
ALIGN = {".p2align", ".align", ".balign"}
PREFIXES = {"lock", "rep", "repe", "repz", "repne", "repnz", "data16", "notrack", "bnd",
            "{vex}", "{vex2}", "{vex3}", "{evex}", "{disp8}", "{disp32}", "{nf}", "cs", "ds",
            "rex64"}


@dataclass
class Line:
    no: int
    kind: str           # "insn", "label", "directive", "other"
    name: str = ""      # mnemonic, label or directive
    operands: str = ""


@dataclass
class Function:
    name: str
    section: str
    start: int          # the line of its label
    end: int            # the line of its .size
    items: list = field(default_factory=list)   # the Lines between
    data: bool = False  # literal data inside the body: not a plain instruction stream


def strip_comment(text):
    quoted = False
    for i, ch in enumerate(text):
        if ch == '"' and (i == 0 or text[i - 1] != "\\"):
            quoted = not quoted
        elif ch == "#" and not quoted:
            return text[:i]
    return text


def classify(no, raw):
    text = strip_comment(raw).rstrip()
    if not text.strip():
        return Line(no, "other")
    found = LABEL.match(text.strip()) if not raw[:1].isspace() else None
    if found:
        return Line(no, "label", found[1].strip('"'))
    body = text.strip()
    head, _, rest = body.partition("\t") if "\t" in body else body.partition(" ")
    if head.startswith("."):
        return Line(no, "directive", head, rest.strip())
    words = body.replace("\t", " ").split()
    while len(words) > 1 and words[0] in PREFIXES:
        words.pop(0)
    return Line(no, "insn", words[0].lower(), " ".join(words[1:]))


class Assembly:
    def __init__(self, text: str):
        self.lines = text.split("\n")
        self.parsed = [classify(i, raw) for i, raw in enumerate(self.lines)]
        self.functions = self._functions()

    def _functions(self):
        section = ".text"
        types, out, open_fn = set(), [], None
        for line in self.parsed:
            if line.kind == "directive":
                if line.name == ".section":
                    section = line.operands.split(",")[0].strip().strip('"')
                elif line.name in (".text", ".data", ".bss"):
                    section = line.name
                elif line.name == ".type" and "@function" in line.operands:
                    types.add(line.operands.split(",")[0].strip().strip('"'))
                elif line.name == ".size" and open_fn is not None:
                    if line.operands.split(",")[0].strip().strip('"') == open_fn.name:
                        open_fn.end = line.no
                        out.append(open_fn)
                        open_fn = None
                        continue
                if open_fn is not None and line.name in (".section", ".text", ".data", ".bss",
                                                         ".pushsection", ".popsection", ".previous"):
                    open_fn.data = True      # the body leaves its section: do not touch it
            if line.kind == "label" and line.name in types and open_fn is None:
                open_fn = Function(line.name, section, line.no, -1)
                continue
            if open_fn is not None:
                if line.kind == "directive" and line.name in DATA:
                    open_fn.data = True
                if line.kind != "other":
                    open_fn.items.append(line)
        return out

    def text(self):
        return "\n".join(self.lines)

    def remove(self, no):
        self.lines[no] = "\t# pare-x86opt removed:" + self.lines[no].rstrip()

    def replace(self, no, text):
        self.lines[no] = text + "\t# pare-x86opt, was:" + strip_comment(self.lines[no]).rstrip()


def module_asm(text: str, triple="x86_64-unknown-linux-gnu",
               layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"):
    """An LLVM module holding nothing but this assembly, for the compiler's own assembler."""
    out = [f'target datalayout = "{layout}"\n', f'target triple = "{triple}"\n']
    for line in text.encode().split(b"\n"):
        escaped = "".join(chr(c) if 0x20 <= c < 0x7F and c not in (0x22, 0x5C) else f"\\{c:02X}"
                          for c in line)
        out.append(f'module asm "{escaped}"\n')
    return "".join(out)

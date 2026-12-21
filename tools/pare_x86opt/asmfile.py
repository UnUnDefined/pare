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
LEAVES = (".section", ".text", ".data", ".bss", ".pushsection", ".popsection", ".previous")
# What an LLVM string literal cannot hold as it stands: anything but printable ASCII, and the
# quote and the backslash. A newline ends a line of assembly and is not part of it.
_ESCAPE = re.compile(rb'[^\x20\x21\x23-\x5b\x5d-\x7e\n]')
_ESCAPED = [b"\\%02X" % c for c in range(256)]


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
    if "#" not in text:
        return text
    quoted = False
    for i, ch in enumerate(text):
        if ch == '"' and (i == 0 or text[i - 1] != "\\"):
            quoted = not quoted
        elif ch == "#" and not quoted:
            return text[:i]
    return text


def classify(no, raw):
    text = strip_comment(raw).rstrip()
    body = text.strip()
    if not body:
        return Line(no, "other")
    found = LABEL.match(body) if not raw[:1].isspace() else None
    if found:
        return Line(no, "label", found[1].strip('"'))
    head, _, rest = body.partition("\t") if "\t" in body else body.partition(" ")
    if head.startswith("."):
        return Line(no, "directive", head, rest.strip())
    words = body.replace("\t", " ").split()
    while len(words) > 1 and words[0] in PREFIXES:
        words.pop(0)
    return Line(no, "insn", words[0].lower(), " ".join(words[1:]))


class Assembly:
    def __init__(self, text: str, only=None, _lines=None, _functions=None):
        """`only`: read just the functions of these names. The rest of the text is kept as it
        is and not looked at, which is most of the work saved when a few functions matter."""
        self.lines = text.split("\n") if _lines is None else _lines
        self.functions = self._read(only) if _functions is None else _functions

    def clone(self):
        """The same text and the same functions, with lines of its own to edit."""
        return Assembly("", _lines=list(self.lines), _functions=self.functions)

    def _read(self, only):
        section = ".text"
        types, out, open_fn = set(), [], None
        for no, raw in enumerate(self.lines):
            if only is not None and open_fn is None and raw[:1] in ("\t", " ", "", "#"):
                continue            # outside the functions asked for, only a label matters
            line = classify(no, raw)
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
                if open_fn is not None and line.name in LEAVES:
                    open_fn.data = True      # the body leaves its section: do not touch it
            if line.kind == "label" and open_fn is None and line.name in (types if only is None else only):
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
    escaped = _ESCAPE.sub(lambda found: _ESCAPED[found[0][0]], text.encode())
    body = b'"\nmodule asm "'.join(escaped.split(b"\n"))
    return (f'target datalayout = "{layout}"\ntarget triple = "{triple}"\n'
            + 'module asm "' + body.decode("ascii") + '"\n')

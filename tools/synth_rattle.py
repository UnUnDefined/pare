"""Lower a bounded u32 expression to Rattle AVX2 and scalar loops.

The contract is rendered directly from the input tree, independently of
instruction selection. The loop proof skeleton and notation come from
tests/programs/assembly in Rattle (Copyright 2026 Anthropic PBC,
SPDX-License-Identifier: Apache-2.0).
"""

from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import proof

OPS = {
    "shl": ("shl", "vpsll"),
    "shr": ("shr", "vpsrl"),
    "min": ("cmov", "vpminu"),
    "max": ("cmov", "vpmaxu"),
    "sat_add": ("add", "vpadd"),
    "sat_sub": ("sub", "vpsub"),
    "add": ("add", "vpadd"),
    "sub": ("sub", "vpsub"),
    "mul": ("imul", "vpmull"),
    "xor": ("xor", "vxor"),
    "and": ("and", "vand"),
    "or": ("or", "vor"),
}
MEMORY = {"dst": (0, "rdi"), "src": (1, "rdx")}
# Seven leaves require at most three simultaneous scalar results and
# eight distinct broadcast registers, including a saturation limit.
MAX_OPS = 6
MAX_U32 = (1 << 32) - 1


def supports(expr) -> bool:
    """Bound proof size and register pressure before rendering any AnTT."""
    remaining = MAX_OPS

    def valid(node):
        nonlocal remaining
        if type(node) is str:
            return node in ("dst", "src", "k")
        if type(node) is int:
            return 0 <= node < 2**32
        if type(node) is not list or len(node) != 3 or remaining <= 0:
            return False
        op, left, right = node
        if op in ("shl", "shr") and type(right) is not int:
            return False
        remaining -= 1
        return type(op) is str and op in OPS and valid(left) and valid(right)

    return valid(expr)


def _formula(expr, lane=False):
    """Natural-number semantics. Truncate at each u32 boundary.

    The scalar argument is bounded by the body's argument contract.
    For a store of k alone the output validity proof still needs a bound
    even before entering the body, hence the final reduction in _contract.
    """
    if expr == "k":
        return "scale"
    if expr in ("dst", "src"):
        array = "to" if expr == "dst" else "from"
        item = f"get_or {array} (i + k) 0" if lane else f"at {array} i"
        return f"({item} % 2 ^ 32)"
    if type(expr) is int:
        return str(expr)
    op, left, right = expr
    a, b = _formula(left, lane), _formula(right, lane)
    if op == "add":
        term = f"{a} + {b}"
    elif op == "mul":
        term = f"{a} * {b}"
    elif op == "shl":
        term = f"{a} * 2 ^ ({b} % 32)"
    elif op == "shr":
        term = f"{a} / 2 ^ ({b} % 32)"
    elif op in ("min", "max"):
        term = f"{op} {a} {b}"
    elif op == "sat_add":
        term = f"min ({a} + {b}) 4294967295"
    elif op == "sat_sub":
        term = f"{a} - {b}"
    elif op == "sub":
        term = f"{a} + 2 ^ 32 - {b}"
    else:
        term = f"bit_{op} {a} {b}"
    return f"(({term}) % 2 ^ 32)"


def _pressure(node):
    """Number of scratch registers needed when the larger child goes first."""
    if type(node) is not list:
        return 1
    a, b = _pressure(node[1]), _pressure(node[2])
    return max(a, b) + (a == b)


class _Loop:
    """Select instructions and record memory accesses in execution order.

    YMM1 is reserved as a temporary for saturating arithmetic. YMM5 and
    higher are loop-invariant broadcasts. Other temporaries are caller-saved
    registers shared by disjoint subtrees, without stack spills.
    """

    def __init__(self, expr, vector, compact=False, scheduled=False):
        self.vector = vector
        self.ops = []
        self.accesses = []
        self.splats = {}
        self.saturation = []
        self.compact = compact
        self.scheduled = scheduled
        self.andn = False
        self.commuted = []
        self.reuse = {}
        if vector and compact:
            # Reuse a lane load across repeated reads of the same operand.
            # The high registers stay live through this vector's last ALU op.
            def uses(node, leaf):
                if type(node) is not list:
                    return int(node == leaf)
                return uses(node[1], leaf) + uses(node[2], leaf)

            for name in MEMORY:
                if uses(expr, name) > 1:
                    reg = str(15 - len(self.reuse))
                    self.reuse[name] = reg
                    self.ops.append(f"vmov {reg} (vaddress {self.memory(name)})")
        regs = ("0", "2", "3", "4") if vector else ("rcx", "r9", "r10", "r11")
        result = self.emit(expr, regs)
        store = "vstore" if vector else "store size32"
        self.ops.append(f"{store} (indexed rdi rax size32 0) {result}")
        self.accesses.append(0)

    def splat(self, value):
        return self.splats.setdefault(value, str(5 + len(self.splats)))

    def memory(self, name):
        area, base = MEMORY[name]
        self.accesses.append(area)
        return f"(indexed {base} rax size32 0)"

    def emit(self, node, regs):
        dst = regs[0]
        if type(node) is not list:
            if self.vector:
                if node in self.reuse:
                    return self.reuse[node]
                if node not in MEMORY:
                    return self.splat(node)
                self.ops.append(f"vmov {dst} (vaddress {self.memory(node)})")
            else:
                if node in MEMORY:
                    arg = f"mem {self.memory(node)}"
                elif node == "k":
                    arg = "reg r8"
                else:
                    arg = f"imm {node}"
                self.ops.append(f"narrow (mov {dst} ({arg}))")
            return dst

        op, left, right = node
        scalar, vector = OPS[op]
        if op in ("shl", "shr"):
            a = self.emit(left, regs)
            if self.vector:
                self.ops.append(f"{vector} size32 {dst} {a} {right & 31}")
                return dst
            self.ops.append(f"narrow ({scalar} {a} {right & 31})")
            return a
        # VANDN combines the complement of a broadcast mask and one AND.
        # Preserve the original XOR in the contract and scalar cleanup.
        if self.scheduled and self.vector and op == "and":
            for load, mask in ((left, right), (right, left)):
                if load in ("dst", "src") and mask == ["xor", "k", MAX_U32]:
                    self.andn = True
                    if load == left:
                        self.commuted.append(("bit_and_comm", mask, load))
                    operand = (
                        f"vreg {self.reuse[load]}"
                        if load in self.reuse
                        else f"vaddress {self.memory(load)}"
                    )
                    self.ops.append(f"vandn size32 {dst} {self.splat('k')} ({operand})")
                    return dst
        # AVX2 can fold a right-hand load into an ALU operation. Saturation
        # uses that operand twice, so load it only once into a register.
        if (
            self.vector
            and op not in ("sat_sub", "sat_add")
            and type(right) is str
            and right in MEMORY
            and right not in self.reuse
        ):
            a = self.emit(left, regs)
            self.ops.append(
                f"{vector} size32 {dst} {a} (vaddress {self.memory(right)})"
            )
            return dst

        # A VEX three-operand instruction can read memory only in its
        # final operand. Justify any exchange in the generated lane proof.
        if (
            self.compact
            and self.vector
            and op in ("mul", "add", "and", "or", "xor", "min", "max")
            and type(left) is str
            and left in MEMORY
            and left not in self.reuse
        ):
            b = self.emit(right, regs)
            self.ops.append(f"{vector} size32 {dst} {b} (vaddress {self.memory(left)})")
            lemma = ("bit_" if op in ("and", "or", "xor") else "") + op + "_comm"
            self.commuted.append((lemma, right, left))
            return dst

        if (
            self.compact
            and not self.vector
            and op in ("mul", "add", "sub", "xor", "and", "or")
            and type(right) is str
            # Model memory words are naturals. Narrow them before bitwise
            # operations and subtraction so operands match the contract
            # and natural subtraction cannot saturate early. k is bounded.
            and (op in ("add", "mul") or right == "k")
        ):
            a = self.emit(left, regs)
            arg = "reg r8" if right == "k" else f"mem {self.memory(right)}"
            self.ops.append(f"narrow ({scalar} {a} ({arg}))")
            return a

        # Schedule either subtree first without commuting the operation.
        if _pressure(left) >= _pressure(right):
            a = self.emit(left, regs)
            b = self.emit(right, tuple(r for r in regs if r != a))
        else:
            b = self.emit(right, regs)
            a = self.emit(left, tuple(r for r in regs if r != b))
        if not self.vector:
            return self.combine_scalar(op, scalar, a, b)

        # AVX2 lacks a saturating add or subtract on 32-bit lanes. Bound
        # the first operand before the ordinary wrapping operation.
        if op == "sat_sub":
            self.saturation.append(("sub_sat", left, right))
            self.ops.append(f"vpmaxu size32 1 {a} (vreg {b})")
            a = "1"
        elif op == "sat_add":
            self.saturation.append(("add_sat", left, right))
            self.ops.append(f"vpsub size32 1 {self.splat(MAX_U32)} (vreg {b})")
            self.ops.append(f"vpminu size32 1 {a} (vreg 1)")
            a = "1"
        self.ops.append(f"{vector} size32 {dst} {a} (vreg {b})")
        return dst

    def combine_scalar(self, op, scalar, a, b):
        if op in ("min", "max"):
            x, y = (a, b) if op == "min" else (b, a)
            self.ops.append(f"narrow (cmp {x} (reg {y}))")
            self.ops.append(f"narrow (cmov below {b} (reg {a}))")
            return b
        self.ops.append(f"narrow ({scalar} {a} (reg {b}))")
        if op in ("sat_sub", "sat_add"):
            # MOV preserves the arithmetic carry/borrow flag for CMOVB.
            limit = 0 if op == "sat_sub" else MAX_U32
            self.ops.append(f"narrow (mov {b} (imm {limit}))")
            self.ops.append(f"narrow (cmov below {a} (reg {b}))")
        return a


def _replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"expected one Rattle template anchor {old!r}")
    return source.replace(old, new)


def _span(source, begin, end, text):
    start = source.index(begin)
    return source[:start] + text + source[source.index(end, start) :]


def _instructions(ops):
    return "".join(f"    ∷ {op}\n" for op in ops)


def _body(source, scalar, vector):
    source = source.replace("`add_scaled`", "Generated u32 map")
    prelude = ["mov rax (imm 0)"]
    for value, reg in vector.splats.items():
        if value != "k":
            prelude.append(f"narrow (mov r9 (imm {value}))")
        base = "r8" if value == "k" else "r9"
        prelude.extend(
            [f"vmovd {reg} {base}", f"vpbroadcast size32 {reg} (vreg {reg})"]
        )
    source = _span(
        source,
        "    vmovd 1 r8",
        "    ∷ label blocks",
        f"    {prelude[0]}\n" + _instructions(prelude[1:]),
    )
    source = _span(source, "    ∷ vpmull", "    ∷ mov rax", _instructions(vector.ops))
    source = _span(
        source, "    ∷ narrow (mov rcx", "    ∷ inc rax", _instructions(scalar.ops)
    )
    before, body = source.split("from std.List", 1)
    names = set(
        re.findall(r"\b[a-z][a-z0-9_]*\b", body.split("code =")[1].split("∷ []")[0])
    )
    names -= {"blocks", "singles", "finish"}
    return (
        before.split("    Instruction,")[0]
        + "    Instruction, "
        + ", ".join(sorted(names))
        + "\nfrom std.List"
        + body
    )


def _vector_rules(loop):
    rules = [
        "lane-joined",
        "mod-mod",
        "now.has_source",
        "now.filled.above (i + k) omega",
    ]
    rules += ["spread" + reg for reg in loop.splats.values()]
    rules.extend(["choose_min", "choose_max", "sub_carry", "add_carry"])
    if loop.andn:
        rules.append("invert_word scale (omega now.has_scale)")
    for lemma, left, right in loop.commuted:
        rules.append(
            f"{lemma} {_formula(left, lane=True)} {_formula(right, lane=True)}"
        )
    for lemma, left, right in loop.saturation:
        # Specialize the bound obligations at this lane. Constant-only
        # subtrees compute by reduction, so no rewrite is necessary.
        parts = f"{_formula(left, lane=True)} {_formula(right, lane=True)}"
        if "get_or" in parts or "scale" in parts:
            rules.append(f"{lemma} {parts} omega omega")
    return rules


def _step(source, loop):
    name = "blocks" if loop.vector else "singles"
    start = source.index(f"    by_{name} :")
    end = source.index("\n\n", start)
    section = source[start:end]
    section = _span(
        section,
        "              within 1 i",
        f"                    by_{name} left",
        "".join(f"              within {a} i omega (\n" for a in loop.accesses),
    )
    if loop.vector:
        rules = _vector_rules(loop)
        anchor = "                          simp (lane-joined,"
        prefix = ""
    else:
        rules = [
            "lane-first size32 k _ is_in",
            "first",
            "mod-mod",
            "now.has_scale",
            "scale_mod",
            "now.has_source",
            "now.filled.above i omega",
        ]
        anchor = "                          rw (lane-first"
        prefix = "                          let scale_mod : scale % 2 ^ 32 ≡ scale = omega now.has_scale in\n"
        rules.extend(["choose_min", "choose_max", "sub_carry", "add_carry"])
    section = (
        section[: section.index(anchor)]
        + prefix
        + "                          simp ("
        + ", ".join(rules)
        + ") omega;\n                    }))"
        + ")" * len(loop.accesses)
    )
    return source[:start] + section + source[end:]


def _proof(source, scalar, vector):
    source = source.replace("`add_scaled`'s", "The generated map's")
    source = _replace(source, "mod-mod, mul-mod-mod", "mod-mod")
    source = _replace(
        source,
        "from native.List use",
        "from Rattle.assembly.specs use synthesized\nfrom native.List use",
    )
    source = _replace(
        source,
        "(get_or to i 0 + scale * get_or from i 0) % 2 ^ 32",
        "synthesized to from scale i",
    )
    source = _step(_step(source, scalar), vector)
    words = ["choose_min", "choose_max", "sub_carry", "add_carry"]
    words.extend(name for name in ("sub_sat", "add_sat") if name in source)
    source = _replace(
        source,
        "from native.List use",
        "from Rattle.Word use " + ", ".join(words) + "\nfrom native.List use",
    )
    hypotheses, names, starts = [], [], []
    for value, reg in vector.splats.items():
        literal = "scale" if value == "k" else str(value)
        hypotheses.append(
            f"        → ((k : ℕ) → k < 8 → lane size32 k (s.vector {reg}) ≡ {literal})\n"
        )
        names.append(f"spread{reg} ")
        starts.append(
            "          (λ k is_in. simp (lane-joined, lane-first size32 0 _ omega) omega)\n"
        )
    source = _replace(
        source,
        "        → ((k : ℕ) → k < 8 → lane size32 k (s.vector 1) ≡ scale)\n",
        "".join(hypotheses),
    )
    source = _replace(
        source, "is_enough _ now", "is_enough " + "_ " * len(names) + "now"
    )
    source = _replace(
        source, "is_enough is_spread now", "is_enough " + "".join(names) + "now"
    )
    source = _replace(
        source, "omega is_spread (record", "omega " + "".join(names) + "(record"
    )
    source = _replace(
        source,
        "          (λ k is_in. simp (lane-joined, lane-first size32 0 _ omega) omega)\n",
        "".join(starts),
    )
    if not names:
        source = _replace(source, "Registers, lane,", "Registers,")
    for library, bitwise in (("Bits", True), ("Nat", False)):
        lemmas = sorted(
            {op for op, _, _ in vector.commuted if op.startswith("bit_") == bitwise}
        )
        if lemmas:
            source = _replace(
                source,
                "from native.List use",
                f"from native.{library} use {', '.join(lemmas)}\nfrom native.List use",
            )
    if vector.andn:
        source = _replace(
            source,
            "mod _ (to from",
            """invert_word : (x : ℕ) → x < 2 ^ 32
    → 4294967295 - x ≡ bit_xor x 4294967295 % 2 ^ 32
invert_word x bound = grind_qf (bit_xor-two-pow-sub-one 32 x)

mod _ (to from""",
        )
        source = _replace(
            source,
            "from native.List use",
            "from native.Bits use bit_xor-two-pow-sub-one\nfrom native.List use",
        )
    # The per-lane bounds for saturation may mention any child operation.
    extra = [
        name
        for name in ("min", "max", "bit_and", "bit_or", "bit_xor")
        if re.search(r"\b" + name + r"\b", source)
    ]
    extra += [f"◌{op}◌" for op in "-/" if f" {op} " in source]
    if extra:
        source = _replace(
            source, "use suc, zero", "use " + ", ".join(extra) + ", suc, zero"
        )
    return source


def transform(project: Path, expr, variant="rattle"):
    """Specialize a fresh proof.create project for encoding or linked proof replay."""
    if not supports(expr):
        raise ValueError("unsupported u32 expression")
    scheduled = variant == "rattle_scheduled"
    compact = scheduled or variant == "rattle_compact"
    scalar = _Loop(expr, False, compact)
    vector = _Loop(expr, True, compact, scheduled)
    src = project / "src"
    body = src / "assembly/specs/AddScaled.antt"
    body.write_text(_body(body.read_text(encoding="utf8"), scalar, vector))
    spec = body.with_name("Lib.antt")
    spec.write_text(_contract(spec.read_text(encoding="utf8"), expr))
    _install_proof(src, scalar, vector)
    if compact:
        from synth_four import add_four, add_singles
        from synth_wide import add_wide

        lemma = src / "Proof.antt"
        text = lemma.read_text() if lemma.exists() else ""
        asm, text = add_four(body.read_text(), text, vector)
        asm, text = add_singles(asm, text, scalar)
        asm, text = add_wide(asm, text, vector, scheduled=scheduled)
        if scheduled:
            from synth_wide import finish_schedule

            asm, text = finish_schedule(asm, text, vector)
        body.write_text(asm)
        if text:
            lemma.write_text(text)
    elif variant != "rattle":
        raise ValueError("unknown Rattle variant")


def _contract(source, expr):
    contract = source.replace("IsScaledSum", "IsMap").replace(
        "scaled_sum", "synthesized"
    )
    formula = _formula(expr)
    if expr == "k":
        formula = "(scale % 2 ^ 32)"
    imports = ["ℕ", "◌<◌"] + [
        n for n in ["bit_and", "bit_or", "bit_xor", "min", "max"] if n in formula
    ]
    imports += [f"◌{op}◌" for op in "%*+-/^" if op in formula]
    contract = _span(
        contract,
        "from Prim.Native.Nat",
        "from native.List",
        "from Prim.Native.Nat use " + ", ".join(imports) + "\n",
    )
    contract = _replace(contract, "(at to i + scale * at from i) % 2 ^ 32", formula)
    return contract


def _install_proof(src, scalar, vector):
    lemma = src / "Proof.antt"
    if lemma.exists():
        root = src / "Lib.antt"
        root.write_text(
            _replace(
                root.read_text(encoding="utf8"),
                "pub mod Proof",
                "pub mod Word\npub mod Proof",
            )
        )
        shutil.copyfile(proof.ROOT / "proof/synthesis/Word.antt", src / "Word.antt")
        lemma.write_text(_proof(lemma.read_text(encoding="utf8"), scalar, vector))
        bridge = src / "Bridge.antt"
        bridge.write_text(
            bridge.read_text(encoding="utf8").replace("IsScaledSum", "IsMap")
        )


def encode(upstream: Path, expr, variant="rattle") -> bytes:
    """Evaluate the Rattle assembler and accept only literal lists of bytes."""
    upstream = upstream.resolve()
    work = proof.ROOT / "target"
    work.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as folder:
        project = Path(folder)
        proof.create(project, upstream, None)
        transform(project, expr, variant)
        checker = upstream / "antt/target/release/antt"
        normal = subprocess.check_output(
            [checker, "nf", "--no-cache", "src/Export.antt", "octets"],
            cwd=project,
            encoding="utf8",
        )
    text = "".join(normal.split())
    if not re.fullmatch(r"some\((?:[0-9]+∷)+\[\]\)", text):
        raise ValueError("Rattle did not encode this expression")
    return bytes(map(int, re.findall(r"[0-9]+", text)))

"""Certificates for what evaluation, linear arithmetic and nine bitwise laws leave undecided.

Two further shapes of theorem against Anthropic's formal x86 model. Each is checked twice:
by `antt check`, and then by the independent kernel `antt-core`, in a folder that holds
nothing but the model's checked files and the run's own. That kernel checks every item
again, takes nothing on trust, and refuses a folder with one item that has no proof. It is
asked by name for one definition that mentions every `cert` of the run, and a certificate
needs its "axioms: none" for what that definition rests on, and its last word, "passed".

`steps`   A window of register instructions. The claim is that of `antt.theorem`: for every
          `CpuModel`, every register state, and every way the processor may resolve its
          choices and undefined results on either side independently, both sequences run to
          completion asking nothing of the rest of the machine, RIP ends exactly past each,
          every live register and flag agrees, and so does the rest of the architectural
          state. The choices are functions here and not lists of a fixed length, and the
          proof goes one instruction at a time, so a window costs the sum of its
          instructions and not the product of their choices. This is what decides
          conditional moves, shifts, bit tests and identities over bitwise operations.

`bisim`   A window that touches memory, rewritten so that every access stays where it was.
          The claim is a bisimulation of the model's effect trees (`ProgEq`): for every
          `CpuModel` and every register state, both sequences put the same requests to the
          rest of the machine in the same order (translations, loads, stores, processor
          choices, undefined results), and whatever each is answered, either both stop with
          the same exit, or both go on and end with RIP as far past the one as past the
          other, every live register and flag equal and the rest equal. Nothing is assumed
          about memory, paging, faults, alignment or processor mode. It cannot say anything
          about a rewrite that drops or adds an access: that is `memory/`, with its premises.

What is trusted and what is not. The proofs of the first shape, and of the second where an
instruction is redundant after the context that precedes it, are written by
`pare_x86_model_engine.bitwise_prover`, as are the lemma libraries all of them use. None of
that is trusted: it is checked. The statement is trusted, and the statement is written
here. A module from the generator is taken only if its `use` lines are the ones vetted
below, its decode claims and its `cert` are, character for character, the text this file
writes from the bytes and the live set, and it declares nothing else under a name the
statement uses. The four definitions a statement is written in (`resolve`, `step`,
`rawStep`, `rest`) and the bisimulation relation are pinned by digest: if the generator's
copy changes, nothing is certified until someone has read the change.
"""

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from . import antt
from .isa import Certificate, Unprovable

PACKAGE = "PareBitwiseEngine"
SCHEMA = "pare.x86opt.antt.trees.v1"
STEP_STRATEGIES = ("refl", "simp_grind", "reflect_bits", "grind_all")
NL = "\n"
ALONE = 6           # how many modules that left a run without a verdict are asked again alone

# sha256 of the text of what a statement is written in, as read and vetted on 2026-12-21.
PINS = {
    # `resolve`, `step`, `rawStep`, `rest` (and helpers that only proofs use)
    "Prelude": "d827c457cc239ccc2e3f2d69ad26220cee0d0aff74e0437deffd3a1231505b34",
    # the `use` lines of the lemma module and the relation `ProgEq`
    "ProgEq": "1cc258bb1af8b8727745e5b683639b63b84cdc3a1685242b97e507513237a988",
}

GPR_NAMES = ("r10, r11, r12, r13, r14, r15, r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, "
             "r27, r28, r29, r30, r31, r8, r9, rax, rbp, rbx, rcx, rdi, rdx, rsi, rsp")

# The names a `steps` module may bring in. The statement uses `step`, `rest`, `Table`,
# `CpuModel`, `Feature`, `decodeBytes`, `baseline`, `Prog`, `ret`, `Mode`, `Regs`, the register
# names and `Instr`; everything else is for the proof.
STEP_HEADER = (
    f"use {PACKAGE}.Prelude.{{bind_step, extract, rest, step, stepAt, step_via_at}}",
    f"use {PACKAGE}.BitwiseLib.{{bv_eq_by_bits, pare_bits_simp, pare_digit_laws}}",
    "use native.Bits.{bit_laws}",
    "use X86.Base.Table",
    "use X86.Config.Config.{CpuModel, Vendor}",
    "use X86.Config.Feature",
    "use X86.Decode.Encodable.{decodeBytes}",
    "use X86.Encode.Portable.{baseline}",
    "use X86.Init.{[], Bool, Nat, addBits, false, refl, some, true, if◌then◌else◌, ◌#◌, ◌+◌, ◌∷◌, ◌≡◌}",
    "use X86.Machine.Prog",
    "use X86.Machine.Prog.Prog.{ret}",
    "use X86.State.Mode.{Mode}",
    "use X86.State.Regs.{Regs, eqGpr}",
    f"use X86.State.Regs.Gpr.{{{GPR_NAMES}}}",
    "use X86.Std.BitVec",
    "use X86.Syntax.Instr.{Instr}",
    "use std.Path.{◌∙◌}",
)

# The same for a `bisim` module written by the generator (a redundant last instruction).
TAIL_HEADER = (
    f"use {PACKAGE}.Prelude.{{rawStep, rest}}",
    f"use {PACKAGE}.MemLib.{{Ensures, Ensures_addb_imm_byte_i, Ensures_bind, Ensures_bind_if_sem, "
    "Ensures_cmp_gpr_i, Ensures_movq_mem_other_i, Ensures_movzbl_mem_i, Ensures_movzwl_mem_i, "
    "Ensures_weaken, Ensures_xorb_mem_byte_i, ProgEq, ProgEq_append, ProgEq_bind_ensures, ProgEq_refl, "
    "movzbl_mem_base_eq_i}",
    f"use {PACKAGE}.BitwiseLib.{{pare_bits_simp, splice_low8_stays_byte}}",
    f"use {PACKAGE}.UnfoldNoMem",
    f"use {PACKAGE}.UnfoldNoReadMem",
    "use X86.Base.Table",
    "use X86.Config.Config.{CpuModel}",
    "use X86.Config.Feature",
    "use X86.Decode.Encodable.{decodeBytes}",
    "use X86.Encode.Portable.{baseline}",
    "use X86.Init.{[], Bool, Nat, addBits, addNat, false, refl, some, true, ◌#◌, ◌+◌, ◌∷◌, ◌≡◌}",
    "use X86.Machine.Prog",
    "use X86.Machine.Prog.{Prog}",
    "use X86.Machine.Prog.Prog.{ask, exit, ret}",
    "use X86.Proofs.Monad.{Prog-bind_assoc}",
    "use X86.State.Mode.{Mode}",
    "use X86.State.Regs.{Regs, eqGpr}",
    f"use X86.State.Regs.Gpr.{{{GPR_NAMES}}}",
    "use X86.Std.BitVec",
    "use X86.Syntax.Instr.{Instr}",
    "use std.Path.{ap, subst, sym, ◌∙◌}",
    "from Prim.Native.Nat use ◌%◌, ◌*◌, ◌<◌",
)

# A `bisim` module written here: a register copy forwarded into the instruction after it.
FORWARD_HEADER = (
    f"use {PACKAGE}.Prelude.{{rawStep, rest}}",
    f"use {PACKAGE}.MemLib.{{Ensures, ProgEq, ProgEq_bind_ensures, ProgEq_refl}}",
    f"use {PACKAGE}.BitwiseLib.{{pare_bits_simp}}",
    f"use {PACKAGE}.Same.{{regs_same}}",
    f"use {PACKAGE}.UnfoldNoMem",
    f"use {PACKAGE}.UnfoldNoReadMem",
    "use X86.Base.Table",
    "use X86.Config.Config.{CpuModel}",
    "use X86.Config.Feature",
    "use X86.Decode.Encodable.{decodeBytes}",
    "use X86.Encode.Portable.{baseline}",
    "use X86.Init.{[], addBits, refl, some, ◌#◌, ◌+◌, ◌∷◌, ◌≡◌}",
    "use X86.Machine.Prog",
    "use X86.Machine.Prog.Prog.{ret}",
    "use X86.State.Mode.{Mode}",
    "use X86.State.Regs.{Regs, eqGpr}",
    f"use X86.State.Regs.Gpr.{{{GPR_NAMES}}}",
    "use X86.Std.BitVec",
    "use X86.Syntax.Instr.{Instr}",
    "use std.Path.{subst}",
)

# A register file in which one register is overwritten with what another holds, where both
# held the same, is that register file. With it an instruction that reads the copy and the
# same instruction reading the original are run from one state in which the two registers
# are the same term, and there the model's two trees are the same tree: no lemma about the
# instruction is needed, whatever it does with memory.
SAME = """-- Generated by Pare: overwriting a register with the value it holds changes nothing.
use X86.Base.Bits.{Bits}
use X86.Base.Table
use X86.Base.Table.{Table}
use X86.Init.{◌==◌, ◌≡◌}
use X86.Proofs.Basics.{by_cases, eq_of_beq, get_set_other}
use X86.State.Regs.{Gpr, Regs, eqGpr}
use std.Path.{ap, sym, ◌∙◌}

pub set_same : (t : Table Gpr (Bits 64)) (a b : Gpr) → Table.get t a ≡ Table.get t b
    → Table.set t a (Table.get t b) ≡ t
set_same t a b h = Table.ext _ _ λ j.
    by_cases (j == a)
      (λ e. rw (Table.get_set t a j (Table.get t b), e) (sym h ∙ ap (Table.get t) (sym (eq_of_beq j a e))))
      (λ e. get_set_other t a j (Table.get t b) e)

pub regs_same : (s : Regs) (a b : Gpr) → Table.get s.gpr a ≡ Table.get s.gpr b
    → record s { gpr = Table.set s.gpr a (Table.get s.gpr b) } ≡ s
regs_same s a b h = ap (λ g. record s { gpr = g }) (set_same s.gpr a b h)
"""


def _digest(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()


_ENGINE = None


def engine():
    """The generator of proofs and lemma libraries, and its runner for the two checkers."""
    global _ENGINE
    if _ENGINE is None:
        try:
            from pare_x86_model_engine import antt_runner, bitwise_prover
        except ImportError as exc:
            raise Unprovable(f"antt: no proof generator ({exc})") from exc
        _ENGINE = (bitwise_prover, antt_runner)
    return _ENGINE


def vocabulary(prover):
    """The two texts a statement's meaning rests on, as the generator has them now."""
    library = prover.MEM_LIB_SRC
    head = library.split("-- Sound Hoare-style postcondition", 1)[0]
    relation = library.split("pub data ProgEq", 1)[1].split("pub ProgEq_refl", 1)[0]
    return {"Prelude": _digest(prover.PRELUDE_SRC), "ProgEq": _digest(head + relation)}


_SUPPORT = None


def support():
    """The modules every certificate here is checked with. Refuses if what a statement is
    written in is no longer the text that was vetted."""
    global _SUPPORT
    if _SUPPORT is None:
        prover, _ = engine()
        try:
            found = vocabulary(prover)
        except IndexError as exc:
            raise Unprovable("antt: the proof generator's libraries have changed shape") from exc
        if found != PINS:
            raise Unprovable("antt: the definitions the statements are written in have changed "
                             "since they were vetted")
        try:
            _SUPPORT = {"UnfoldNoMem": prover._build_unfold_no_mem(),
                        "UnfoldNoReadMem": prover._build_unfold_no_readmem(),
                        "UnfoldDecode": prover._build_unfold_decode(),
                        "Prelude": prover.PRELUDE_SRC,
                        "BitwiseLib": prover._build_bitwise_lib_src(),
                        "MemLib": prover.MEM_LIB_SRC,
                        "Same": SAME}
        except OSError as exc:
            raise Unprovable(f"antt: no model to build the libraries from ({exc})") from exc
    return _SUPPORT


def available():
    try:
        _, runner = engine()
        return bool(antt.available() and runner.available() and support())
    except Unprovable:
        return False


def prover_id():
    """A refusal is a refusal by the generator's proof scripts and this file's, these
    libraries and these strategies. A change to any of them asks again."""
    prover, _ = engine()
    sources = hashlib.sha256(Path(prover.__file__).read_bytes() + Path(__file__).read_bytes()).hexdigest()
    blob = SCHEMA + "".join(support().values()) + ",".join(STEP_STRATEGIES) + sources
    return hashlib.sha256(blob.encode("utf8")).hexdigest()[:16]


# --- the statements --------------------------------------------------------------------------

def dialect(job):
    """The model's decoder for 64-bit code on a processor with these features. CMOV is in no
    baseline of the model's and in every x86-64 processor."""
    names = ["cmov"]
    for name in job.features:
        if name not in antt.FEATURES:
            raise Unprovable(f"antt: no model feature for {name}")
        if antt.FEATURES[name] not in names:
            names.append(antt.FEATURES[name])
    return "(baseline Mode.long64 [ " + ", ".join("Feature." + n for n in names) + " ])"


def decodes(job):
    """{name: claim} that each instruction's bytes decode, under the model's own decoder, to
    some instruction: `p` for the original, `q` for the replacement."""
    where = dialect(job)
    out = {}
    for side, group in (("p", job.before), ("q", job.after)):
        for i, raw in enumerate(group):
            out[f"{side}{i}"] = [f"unfoldable pub {side}{i} : (i : Instr) × "
                                 f"(decodeBytes {where} {antt._bytes(raw)} ≡ some i)"]
    return out


def _chain(side, group, call):
    """The sequence as nested binds over the model's `Prog`, from the state `r`."""
    if not group:
        return "ret r"
    text, state = "", "r"
    for i, raw in enumerate(group):
        step = call(i, f"{side}{i}", len(raw), state)
        if i == len(group) - 1:
            text += step
        else:
            state = f"s{i + 1}"
            text += f"Prog.bind ({step}) λ {state}. "
    return text


def steps_statement(job):
    """What a `steps` certificate claims, as the lines of its declarations."""
    def run(side, group):
        upper = side.upper()
        return _chain(side, group, lambda i, name, n, s: f"step (ch{upper} {i}) (a{upper} {i}) {name}.0 {n} c {s}")

    def rip(group):
        return "r.rip" + "".join(f" + {len(raw)} # 64" for raw in group)

    claims = [f"(({run('p', job.before)}) ≡ ret t)", f"(({run('q', job.after)}) ≡ ret u)",
              f"(t.rip ≡ {rip(job.before)})", f"(u.rip ≡ {rip(job.after)})"]
    claims += [f"(Table.get t.gpr {g} ≡ Table.get u.gpr {g})" for g in antt.GPRS if g in job.live]
    claims += [f"(t.flags.{f} ≡ u.flags.{f})" for f in antt.FLAGS if f in job.live]
    claims += [f"(Table.get t.gpr {g} ≡ Table.get u.gpr {g})" for g in antt.EXTENDED]
    claims.append("(rest t ≡ rest u)")
    cert = ["pub cert : (chP chQ : Nat → Nat → Bool) (aP aQ : Nat → Nat → Nat → Nat) (c : CpuModel) (r : Regs)",
            "    → (t u : Regs)"] + [f"      × {claim}" for claim in claims]
    return dict(decodes(job), cert=cert), {}


def relation(job):
    """`LiveEq t u`: what the end of the original (`t`) and of the replacement (`u`) share."""
    longer = sum(map(len, job.before)) - sum(map(len, job.after))
    if longer < 0:
        raise Unprovable("antt: the replacement is longer than what it replaces")
    parts = [f"(t.rip ≡ u.rip + {longer} # 64)" if longer else "(t.rip ≡ u.rip)"]
    parts += [f"(Table.get t.gpr {g} ≡ Table.get u.gpr {g})" for g in antt.GPRS if g in job.live]
    parts += [f"(t.flags.{f} ≡ u.flags.{f})" for f in antt.FLAGS if f in job.live]
    parts += [f"(Table.get t.gpr {g} ≡ Table.get u.gpr {g})" for g in antt.EXTENDED]
    parts.append("(rest t ≡ rest u)")
    return parts


def bisim_statement(job):
    """What a `bisim` certificate claims: declarations, and the one definition among them."""
    def run(side, group):
        return _chain(side, group, lambda i, name, n, s: f"rawStep {name}.0 {n} c {s}")

    declarations = decodes(job)
    declarations["LiveEq"] = ["unfoldable pub LiveEq : Regs → Regs → Type 0"]
    declarations["cert"] = ["pub cert : (c : CpuModel) (r : Regs) → ProgEq LiveEq",
                            f"    ({run('p', job.before)})", f"    ({run('q', job.after)})"]
    return declarations, {"LiveEq": "LiveEq t u = " + " × ".join(relation(job))}


DECLARATION = re.compile(r"(?:unfoldable |abbrev )?(?:pub )?([A-Za-z_][A-Za-z0-9_']*) : ")


def vet(text, header, statement):
    """Refuse `text` unless it is a module with exactly the vetted imports that declares the
    statement's names with the statement's text, each once, and nothing under a name it
    imports. Whatever else it declares is lemmas and proofs, which the checker judges."""
    declarations, definitions = statement
    lines = text.split(NL)
    if (not lines[0].startswith("--") or tuple(lines[1:1 + len(header)]) != tuple(header)
            or lines[1 + len(header)] != ""):
        raise Unprovable("antt: a generated proof does not import what was vetted")
    imported = set(re.findall(r"[A-Za-z_][A-Za-z0-9_']*", NL.join(header)))
    found, defined, n = {}, {}, 1 + len(header)
    while n < len(lines):
        line = lines[n]
        n += 1
        if not line or line[0] == " " or line.startswith("--") or line.startswith("unfolding "):
            continue
        match = DECLARATION.match(line)
        if match:
            block = [line]
            while n < len(lines) and lines[n].startswith(" "):
                block.append(lines[n])
                n += 1
            if match[1] in found or match[1] in imported:
                raise Unprovable(f"antt: a generated proof declares `{match[1]}` over another")
            found[match[1]] = block
            continue
        name = line.split(" ", 1)[0]
        if name not in found:
            raise Unprovable("antt: a generated proof has a line that is no declaration")
        defined.setdefault(name, []).append(line)
    for name, expected in declarations.items():
        if found.get(name) != expected:
            raise Unprovable(f"antt: a generated proof states `{name}` otherwise than asked")
    for name, expected in definitions.items():
        if defined.get(name) != [expected]:
            raise Unprovable(f"antt: a generated proof defines `{name}` otherwise than asked")
    return text


# --- the proofs ------------------------------------------------------------------------------

def _generator_job(prover, job, asm):
    return prover.RewriteJob(key=job.key, before=tuple(raw.hex() for raw in job.before),
                             after=tuple(raw.hex() for raw in job.after),
                             asm_before=tuple(asm[0]), asm_after=tuple(asm[1]),
                             live_out=tuple(sorted(job.live)), features=tuple(job.features),
                             kind="redundant")


def steps_module(job, asm, strategy):
    """The generator's proof of a register window, under this file's statement."""
    prover, _ = engine()
    try:
        text = prover.generate_pure_theorem(_generator_job(prover, job, asm), strategy)
    except (IndexError, KeyError, ValueError) as exc:
        raise Unprovable(f"antt: no proof script for this window ({exc})") from exc
    return vet(text, STEP_HEADER, steps_statement(job))


def tail_module(job, asm):
    """The generator's proof that the last instruction is redundant after the others, which
    may read memory: they establish a fact about the registers, keep it, and under it the
    last instruction changes nothing that is live."""
    prover, _ = engine()
    try:
        text = prover.generate_mem_bisim_theorem(_generator_job(prover, job, asm))
    except (IndexError, KeyError, ValueError) as exc:
        raise Unprovable(f"antt: no proof script for this window ({exc})") from exc
    if text is None:
        raise Unprovable("antt: no register fact known to make the last instruction redundant")
    return vet(text, TAIL_HEADER, bisim_statement(job))


def forward_module(job, copy):
    """`copy ; I` against `copy ; I'`, where `I'` reads the copy's source wherever `I` read its
    destination and both are of one length. Written here in full. `copy` names the two
    registers (destination, source); wrong names cannot certify, the first lemma fails."""
    if len(job.before) != 2 or len(job.after) != 2 or job.before[0] != job.after[0]:
        raise Unprovable("antt: not a copy and the instruction after it")
    if len(job.before[1]) != len(job.after[1]):
        raise Unprovable("antt: forwarding changes the length of an instruction that touches memory")
    if not copy or copy[0] not in antt.GPRS or copy[1] not in antt.GPRS:
        raise Unprovable("antt: the first instruction is not a copy between two registers")
    to, source = copy
    declarations, definitions = bisim_statement(job)
    n0, n1 = len(job.before[0]), len(job.before[1])
    state = f"(record s {{ gpr = Table.set s.gpr {to} (Table.get s.gpr {source}) }})"
    reflexive = "(" + ", ".join(["refl"] * len(relation(job))) + ")"
    lines = ["-- Generated by Pare: a register copy forwarded into an instruction that touches memory",
             *FORWARD_HEADER, "", *declarations["LiveEq"], definitions["LiveEq"], ""]
    for name in ("p0", "p1", "q0", "q1"):
        lines += [*declarations[name], "unfolding X86.Proofs.Unfold.all", f"{name} = (_, refl)", ""]
    lines += [
        f"copied : (c : CpuModel) (r : Regs) → Ensures (λ s. Table.get s.gpr {to} ≡ Table.get s.gpr {source}) "
        f"(rawStep p0.0 {n0} c r)",
        f"unfolding {PACKAGE}.UnfoldNoReadMem.all rawStep p0",
        "copied c r = Ensures.retE (BitVec.ext _ _ (simp pare_bits_simp))",
        "",
        f"alike : (c : CpuModel) (s : Regs) → ProgEq LiveEq (rawStep p1.0 {n1} c {state}) "
        f"(rawStep q1.0 {n1} c {state})",
        f"unfolding {PACKAGE}.UnfoldNoMem.all rawStep p1 q1 LiveEq rest",
        f"alike c s = ProgEq_refl (λ u. {reflexive}) _",
        "",
        f"after : (c : CpuModel) (s : Regs) → Table.get s.gpr {to} ≡ Table.get s.gpr {source} "
        f"→ ProgEq LiveEq (rawStep p1.0 {n1} c s) (rawStep q1.0 {n1} c s)",
        f"after c s h = subst (λ x. ProgEq LiveEq (rawStep p1.0 {n1} c x) (rawStep q1.0 {n1} c x)) "
        f"(regs_same s {to} {source} h) (alike c s)",
        "",
        *declarations["cert"],
        "unfolding p0 q0",
        f"cert c r = ProgEq_bind_ensures (rawStep p0.0 {n0} c r) (λ s1. rawStep p1.0 {n1} c s1) "
        f"(λ s1. rawStep q1.0 {n1} c s1) (copied c r) (after c)",
    ]
    return vet(NL.join(lines) + NL, FORWARD_HEADER, (declarations, definitions))


# --- the two checkers ------------------------------------------------------------------------

def _good(verdicts, name):
    admitted, rejected, holes = verdicts.get(name, (0, 1, 0))
    return admitted > 0 and rejected == 0 and holes == 0


def _run(command, root, cache, log, timeout):
    """A checker's exit status and what it printed, through a file: the second checker prints
    megabytes, and a pipe that size has stalled here. None if it did not finish."""
    _, runner = engine()
    env = dict(os.environ, TERM="dumb", ANTT_HOME=str(runner.ANTT_HOME), ANTT_CACHE_DIR=str(cache))
    try:
        with open(log, "wb") as out:
            status = subprocess.run(command, cwd=root, env=env, stdout=out, stderr=subprocess.STDOUT,
                                    timeout=timeout).returncode
    except (subprocess.TimeoutExpired, OSError):
        return None, ""
    return status, Path(log).read_text(encoding="utf8", errors="replace")


def _check(modules, root, cache, timeout=900):
    """`antt check` over the support modules and `modules`, in a project of their own with
    its own cache folder. Returns {module: (admitted, rejected, holes)}; empty if the checker
    did not finish or did not admit the libraries whole."""
    _, runner = engine()
    root, cache = Path(root).resolve(), Path(cache).resolve()
    shutil.rmtree(root, ignore_errors=True)
    source = root / PACKAGE
    source.mkdir(parents=True)
    runner.populate_isolated_cache(cache)       # the model's own checked files, by link
    (root / "antt-project.json").write_text(json.dumps({
        "name": PACKAGE, "src": PACKAGE, "native-extensions": ["nat"],
        "mounts": {"X86": str(runner.X86_MODEL_ANTT), "std": str(runner.STD_LIB),
                   "native": str(runner.NATIVE_LIB)}}, indent=2), encoding="utf8")
    every = {**support(), **modules}
    for name, text in every.items():
        (source / f"{name}.antt").write_text(text, encoding="utf8")
    (source / "Lib.antt").write_text("".join(f"pub mod {name}{NL}" for name in every), encoding="utf8")
    status, output = _run([str(runner.ANTT_BIN), "check", "-j", "2", PACKAGE], root, cache,
                          root / "check.log", timeout)
    if status is None:
        return {}
    verdicts = antt.verdicts(output, PACKAGE)
    if not all(_good(verdicts, m) for m in support()):
        return {}                   # a refused library proves nothing, and refutes nothing
    return verdicts


def _first_round(modules, workdir, depth=0):
    """Which of `modules` the checker admits whole. A module that left the run without a
    verdict (a proof that exhausts the checker takes the rest of its run down) is asked
    again by itself."""
    if not modules:
        return set()
    workdir = Path(workdir)
    verdicts = _check(modules, workdir, workdir / "_cache")
    admitted = {m for m in modules if _good(verdicts, m)}
    silent = [m for m in modules if m not in verdicts]
    if silent and len(modules) > 1 and depth == 0:
        for n, name in enumerate(silent[:ALONE]):
            admitted |= _first_round({name: modules[name]}, workdir / f"alone-{n}", depth=1)
    return admitted


def roll(names):
    """A module that names every `cert` of a run once. Asked about its one definition, the
    second checker answers for all that the definition rests on, and so for each of them."""
    body = "tt"
    for name in reversed(list(names)):
        body = f"seen {name}.cert ({body})"
    return ("-- Generated by Pare: every certificate of this run, named once." + NL
            + "".join(f"use {PACKAGE}.{name}{NL}" for name in names) + NL
            + "seen : {A : Type 0} → A → Unit {0} → Unit {0}" + NL + "seen _ u = u" + NL + NL
            + "pub all : Unit {0}" + NL + f"all = {body}" + NL)


def _second_round(modules, workdir, timeout=900):
    """The modules of `modules` that the independent kernel confirms. In a folder that holds
    nothing but the model's checked files and this run's, `antt-core` checks every item of
    every file again and takes nothing on trust; it refuses the folder for one item without
    a proof (an axiom, a hole) or one file that says a declaration was refused. It is asked
    for `Roll.all` by name, so each `cert` that `all` names is a definition it holds, and it
    must print "axioms: none" for what `all` rests on."""
    if not modules:
        return set()
    _, runner = engine()
    workdir = Path(workdir).resolve()
    everything = dict(modules, Roll=roll(modules))
    verdicts = _check(everything, workdir, workdir / "_cache", timeout)
    confirmed = False
    if all(_good(verdicts, name) for name in everything):
        status, output = _run([str(runner.ANTT_CORE_BIN), "--allow-native-ext", "nat", "--hashes", "-j", "2",
                               "--show", f"{PACKAGE}.Roll.all", str(workdir / "_cache")],
                              workdir, workdir / "_cache", workdir / "kernel.log", timeout)
        shown = re.search(r'content hash of the statement of "' + re.escape(f"{PACKAGE}.Roll.all")
                          + r'": [0-9a-f]{64}[^\n]*\n-- it rests on [^\n]*axioms: ([^\n;]*)', output)
        confirmed = (status == 0 and output.rstrip().endswith("passed") and bool(shown)
                     and shown[1].strip() == "none")
    if confirmed:
        return set(modules)
    if len(modules) > 1:            # one bad module must not cost the others their certificate
        out = set()
        for n, name in enumerate(modules):
            out |= _second_round({name: modules[name]}, workdir / f"alone-{n}", timeout)
        return out
    return set()


def certify(requests, workdir):
    """Certificates for windows the first four strategies left. `requests`: for each, the
    `antt.Job`, the assembly text of both sides (hints for the proof script, no part of any
    statement), whether an instruction touches memory, and the registers of a leading copy
    if there is one. Returns a Certificate or an Unprovable each, in order."""
    out = [None] * len(requests)
    try:
        base = support()
    except Unprovable as refusal:
        return [refusal] * len(requests)
    workdir = Path(workdir)
    start = time.perf_counter()
    accepted, texts = {}, {}            # request -> (module name, strategy); module name -> text
    pending = []
    for n, (job, asm, memory, copy) in enumerate(requests):
        if not memory:
            pending.append(n)
            continue
        name = "B" + job.key[:24]
        try:
            if len(job.before) == len(job.after) == 2 and job.before[0] == job.after[0]:
                texts[name], strategy = forward_module(job, copy), "bisim-forward"
            elif tuple(job.before[:-1]) == tuple(job.after):
                texts[name], strategy = tail_module(job, asm), "bisim-tail"
            else:
                raise Unprovable("antt: a rewrite inside a window that touches memory, of no shape "
                                 "a bisimulation is written for")
            accepted[n] = (name, strategy)
        except Unprovable as refusal:
            out[n] = refusal
    admitted = _first_round({accepted[n][0]: texts[accepted[n][0]] for n in accepted}, workdir / "bisim")
    for n in [n for n in accepted if accepted[n][0] not in admitted]:
        out[n] = Unprovable("antt: the bisimulation's proof was not accepted")
        del accepted[n]
    for strategy in STEP_STRATEGIES:
        if not pending:
            break
        round_, still = {}, []
        for n in pending:
            job, asm, _, _ = requests[n]
            name = "S" + job.key[:24] + strategy.replace("_", "")
            try:
                round_[n] = (name, steps_module(job, asm, strategy))
            except Unprovable as refusal:
                out[n] = refusal
        admitted = _first_round({name: text for name, text in round_.values()}, workdir / f"steps-{strategy}")
        for n, (name, text) in round_.items():
            if name in admitted:
                accepted[n], texts[name] = (name, "steps-" + strategy), text
            else:
                still.append(n)
                out[n] = Unprovable("antt: no strategy that follows the effect tree decides this window")
        pending = still
    confirmed = _second_round({name: texts[name] for name, _ in accepted.values()}, workdir / "kernel")
    seconds = (time.perf_counter() - start) / max(1, len(requests))
    for n, (name, strategy) in accepted.items():
        job = requests[n][0]
        if name not in confirmed:
            out[n] = Unprovable("antt: the independent kernel did not confirm the proof")
            continue
        sha = _digest("".join(base.values()) + texts[name])
        out[n] = Certificate(
            key=job.key, backend="antt", spec=antt.spec(), axioms="none", verdict="accepted",
            universal=True, theorem_sha256=sha, seconds=round(seconds, 3),
            detail={"strategy": strategy, "choices": [], "live": sorted(job.live),
                    "checked_by": "antt check, then antt-core"})
    return out

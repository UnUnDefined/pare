"""The slow parts of symbolic execution and of writing queries, in Rust (`tools/evis_accel/src`, rustc alone, no crates).

    EVIS_RUST_SYMEX=1        in Rust. This is the default if the library is there or can be built, else it is 0
    EVIS_RUST_SYMEX=0        the Python in `solver.py`, `inductive.py`, `fast_reject.py`, `model_check.py` and z3-py: the reference
    EVIS_RUST_SYMEX=verify   both, one after the other. The first difference ends the process with `Differs`

Nothing here has a meaning of its own.  The native code reads the terms of Z3 where they are, in the libz3 that z3-py
has loaded, and makes new ones there.  So what can be compared is compared exactly: a query is the same text, byte for
byte, and a term is the same node of Z3, not an equivalent one.  Both solvers get what they always got.  Whatever the native
code does not know (a function, a floating-point sort, an operand that has to be converted) it leaves to the reference.

In place of                                               here
    solver.Printer, solver.Symbols, solver.Evaluator      the same classes, their work done on a flat array of nodes
    solver.extract, bv, byte_of, from_bytes               the same calls of libz3 in the same order
    34 functions of z3-py (`replacements` in terms.rs)    the same, for operands that are plain bit vectors and truth values
    inductive.affine_zero                                 `require_affine` and `affine_queries` in one walk
    fast_reject.FastEvaluator.refuted                     16 inputs at once
    model_check.check_instructions                        the same random states, drawn from the same generator

`x86sem.py` calls `install` before it takes its own names from `solver.py`, and `attach` at its end.

SOURCES is the digest of the Rust sources.  This file is part of the key of every proof (`proofs.key` hashes this package), so a
change there is a change here, and what was proved with other native code is not found again.  A library that was not
made from these sources is built again or not used.

REFERENCES are the digests of the Python that the native code stands for.  Where that was changed the native code is not used
until somebody has looked: say `verify`, which goes on nevertheless, run tools/test_evis_wc_rust_symex.py, and put in what
`python3 -m pare_x86_core.smt_emit` prints in tools/.
"""

from __future__ import annotations

import ctypes
from functools import lru_cache
from importlib.machinery import ExtensionFileLoader, SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
import os
from pathlib import Path
import platform
import random
import re
import shutil
import signal
import subprocess
import sys
from typing import Callable, Dict, List, Optional

import iced_x86 as iced
import z3 as z

from . import fast_reject, solver

SOURCES = "d8043d4c47d814667cf644914c564180be3dce701aa1230f7f499b3339c2fdc3"
REFERENCES = {"solver.py": "126eb0817d378b5f6eb7b4da839490589b86a78f1259e8f255aa132dad8a8fb6",
              "fast_reject.py": "f5c7738b23a50bf1b29e729e2aaacdbcedc15c88b72c961e5f181dfbfa728ccc",
              "z3.py": "4b6130ea4f9f98d1c119e3e854802b11182a6f83c0057a29bb0bd53550299ca1",
              "inductive.py": "e3deb76f5d8d08d68cb6b0765e116ba2af3b80f5edfbaada2dd0e6ca6df8ad8a",
              "model_check.py": "7b2d75a5669196e0a6c82d41dbd6898f6fc66b61de30689ff2e163f704c0751b"}
PARTS = {"solver.py": "Printer Symbols Evaluator Reject _OPS _z3_text bv byte_of extract from_bytes is_constant require subterms".split(),
         "inductive.py": "affine_queries affine_zero require_affine".split()}       # of these files no more than that counts

HERE = Path(__file__).resolve().parents[1] / "evis_accel"
LIBRARY = Path(os.environ.get("EVIS_ACCEL_OUT") or HERE.parent.parent / "target/evis_accel/libevis_accel.so")
OPERATORS = ("TRUE FALSE EQ DISTINCT ITE AND OR IFF XOR NOT IMPLIES BNUM BNEG BADD BSUB BMUL BUDIV BUREM ULEQ SLEQ UGEQ SGEQ ULT SLT UGT SGT "
             "BAND BOR BNOT BXOR CONCAT SIGN_EXT ZERO_EXT EXTRACT BSHL BLSHR BASHR UNINTERPRETED SELECT STORE").split()
OWN = ("bv", "extract", "byte_of", "from_bytes")  # of solver.py. The other replacements are for z3-py

native = None                                    # the module `evis_z3` of the library
CHECK = False                                    # verify: ask the reference too
ORIGINAL: Dict[str, Callable] = {}               # what was replaced, by the name in terms.rs
STATS = {"left to Python": 0, "compared": 0}


class Differs(BaseException):
    """The native code and the reference do not say the same.  Not an `Exception`: no proof may take it for a refusal."""


def mode() -> str:
    said = os.environ.get("EVIS_RUST_SYMEX", "")
    if said not in ("", "0", "1", "verify"):
        raise ValueError(f"EVIS_RUST_SYMEX={said}: it is 0, 1 or verify")
    return said


# ---------------------------------------------------------------------------
# The library
# ---------------------------------------------------------------------------


def sources() -> str:
    """The digest of the sources as they are now."""
    return solver.digest(b"".join(f.read_bytes() for f in sorted((HERE / "src").glob("*.rs"))))


@lru_cache(None)
def reference(name: str) -> str:
    """The digest of a file of Python that native code stands for, or of those PARTS of it"""
    text = (Path(z.z3.__file__) if name == "z3.py" else Path(__file__).with_name(name)).read_text()
    if name in PARTS:
        found = [re.search(rf"^(?:def |class )?{part}\b.*?(?=^\S|\Z)", text, re.M | re.S) for part in PARTS[name]]
        text = "".join(m[0] if m else "" for m in found)
    return solver.digest(text.encode())


def _changed(*names: str) -> str:
    """What was changed since REFERENCES were written, in words"""
    new = [name for name in names if reference(name) != REFERENCES[name]]
    return f"{', '.join(new)}: changed, and REFERENCES in smt_emit.py not" if new else ""


def _as_known(name: str) -> bool:
    """May the native code stand for the functions of this file?"""
    why = _changed(name)
    if why and not CHECK:
        print(f"{why}. Python does it.", file=sys.stderr)
    return CHECK or not why


def _made_from_these() -> bool:
    return LIBRARY.exists() and SOURCES.encode() in LIBRARY.read_bytes()


def _load() -> str:
    """Loads the library, after a build if there is none for these sources.  Returns why that is not possible."""
    global native
    if sys.version_info[:2] != (3, 12) or platform.python_implementation() != "CPython" or getattr(sys, "abiflags", ""):
        return "it is made for CPython 3.12"
    if not _made_from_these():
        if sources() != SOURCES:
            return "tools/evis_accel/src was changed, and SOURCES in smt_emit.py was not"
        if not shutil.which("rustc"):
            return "there is no library, and no rustc to build it"
        run = subprocess.run(["bash", HERE / "build.sh"], capture_output=True, text=True, env={**os.environ, "EVIS_ACCEL_OUT": str(LIBRARY)})
        if run.returncode or not _made_from_these():
            return f"tools/evis_accel/build.sh failed: {run.stderr[-500:]}"
    loader = ExtensionFileLoader("evis_z3", str(LIBRARY))
    spec = spec_from_loader("evis_z3", loader)
    module = module_from_spec(spec)
    loader.exec_module(module)
    if module.source != SOURCES:
        return "the library is not made from these sources"
    probe = z.BitVecVal(5, 8)
    more = [z.Z3_BOOL_SORT, z.Z3_BV_SORT, z.Z3_ARRAY_SORT, z.Z3_NUMERAL_AST, z.Z3_APP_AST, z.Z3_INT_SYMBOL, z.Z3_PARAMETER_INT]
    classes = [z.Ast, z.FuncDecl, z.Sort, type(z.main_ctx().ref()), z.Context, z.FuncDeclRef, z.BitVecRef, z.BitVecNumRef, z.BoolRef]
    bvadd = ctypes.cast(z.z3core.Z3_mk_bvadd.__defaults__[0].f, ctypes.c_void_p).value
    got = module.setup(bvadd, [getattr(z, "Z3_OP_" + name) for name in OPERATORS], more, classes, vars(z.z3), probe,
                       pointer(probe))
    if got[0] != probe.get_id() or type(got[1]) is not z.Ast or ctypes.cast(got[1], ctypes.c_void_p).value != pointer(probe):
        return "the library does not see the terms of this z3-py"
    native = module
    return ""


def pointer(term) -> int:
    return ctypes.cast(term.ast, ctypes.c_void_p).value


# ---------------------------------------------------------------------------
# Comparing
# ---------------------------------------------------------------------------


def same(a, b) -> bool:
    """The same value, and for terms the same node in an object of the same class."""
    if type(a) is not type(b):
        return False
    if isinstance(a, z.AstRef):
        return a.ctx is b.ctx and pointer(a) == pointer(b)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(same, a, b))
    return a == b


def shown(x) -> str:
    """Without the printer of z3-py, which would come back here."""
    if isinstance(x, (list, tuple)):
        return f"({', '.join(map(shown, x))})"
    return f"{type(x).__name__} at {pointer(x):#x}" if isinstance(x, z.AstRef) and x.ast else repr(x)[:500]


def _outcome(f: Callable, args, more) -> tuple:
    try:
        return "returns", f(*args, **more)
    except Exception as e:
        return "raises", type(e), str(e), e


def agreed(name: str, ours: Callable, reference: Callable, *args, **more):
    """What both say.  Terms are compared while both are alive: then one node has one address."""
    a, b = _outcome(ours, args, more), _outcome(reference, args, more)
    STATS["compared"] += 1
    if a[0] != b[0] or not (same(a[1], b[1]) if a[0] == "returns" else a[1:3] == b[1:3]):
        raise Differs(f"{name}{shown(args)}: {shown(a[1:3])} in Rust, {shown(b[1:3])} in Python")
    if a[0] == "raises":
        raise b[3]
    return a[1]


def _pick(name: str, out, reference: Callable, *args):
    """`out` is what the native code says, None if it leaves the question to the reference."""
    if out is None:
        STATS["left to Python"] += 1
        return reference(*args)
    return agreed(name, lambda *_: out, reference, *args) if CHECK else out


# ---------------------------------------------------------------------------
# In place of solver.py and fast_reject.py
# ---------------------------------------------------------------------------


class Printer(solver.Printer):
    __doc__ = solver.Printer.__doc__

    def __init__(self) -> None:
        super().__init__()
        self._native = None

    def _ask(self, ask, term, *more):
        if self._native is None:
            self._native = native.printer(term.ctx)
        return ask(self._native, term, *more)

    def lines(self, term, declare=True):
        return _pick("Printer.lines", self._ask(native.printer_lines, term, declare), super().lines, term, declare)

    def query(self, bad):
        return _pick("Printer.query", self._ask(native.printer_query, bad), super().query, bad)


class Symbols(solver.Symbols):
    __doc__ = solver.Symbols.__doc__

    def __init__(self) -> None:
        super().__init__()
        self._native = None
        adopt(sys._getframe(1).f_globals)                    # `Obligations` of some copy of inductive.py makes one of these before it owes anything

    def __call__(self, term):
        if self._native is None:
            self._native = native.symbols(term.ctx)
        out = native.symbols_of(self._native, term)
        return _pick("Symbols", out, super().__call__, term) if out is None or CHECK else out


class Evaluator(solver.Evaluator):
    __doc__ = solver.Evaluator.__doc__

    def __init__(self, terms):
        roots = self._keep = list(terms)
        self._native = None
        if type(self)._compile is _Evaluator._compile:       # `meaning.py` has operators of its own
            self._native = native.evaluator(roots)
        if self._native is None:
            super().__init__(roots)

    def __getattr__(self, name):
        if name in ("code", "outputs") and "_keep" in self.__dict__:       # the program in Python, when somebody wants it
            _Evaluator.__init__(self, self._keep)
            return self.__dict__[name]
        raise AttributeError(name)

    def run(self, values):
        if self._native is None:
            return super().run(values)
        return _pick("Evaluator.run", native.evaluator_run(self._native, values), super().run, values)


class FastEvaluator(fast_reject.FastEvaluator):
    __doc__ = fast_reject.FastEvaluator.__doc__

    def __init__(self) -> None:
        super().__init__()
        self._native = None

    def refuted(self, bad):
        if self._native is None:
            self._native = native.fast(bad.ctx, fast_reject.VECTORS)
        row = native.fast_refuted(self._native, bad, fast_reject.symbol)
        if row is None:
            return super().refuted(bad)
        reference = super().refuted
        return _pick("FastEvaluator.refuted", row, lambda bad: -1 if (r := reference(bad)) is None else r, bad) if row >= 0 else self._none(reference, bad)

    @staticmethod
    def _none(reference, bad):
        if CHECK and reference(bad) is not None:
            raise Differs(f"FastEvaluator.refuted: no model in Rust, one in Python for {bad}")
        return None


_Printer, _Symbols, _Evaluator, _FastEvaluator = solver.Printer, solver.Symbols, solver.Evaluator, fast_reject.FastEvaluator


# ---------------------------------------------------------------------------
# In place of inductive.py
# ---------------------------------------------------------------------------


class _Owes:
    """As much of `inductive.Obligations` as the reference needs."""

    def __init__(self) -> None:
        self.affine, self.symbols, self.queries = {}, _Symbols(), []

    def owe(self, what, bad):
        self.queries.append((what, bad))


def _affine_zero_for(original):
    def affine_zero(ctx, what, term):
        if term.get_id() in ctx.affine:
            return
        got = native.affine(term, 256)
        if got is None:
            STATS["left to Python"] += 1
            original(ctx, what, term)
            return

        def ours():
            if isinstance(got, str):
                raise solver.Reject(got)
            return [(f"{what}[{start}]", text) for start, text in got]

        def reference():
            owes = _Owes()
            original(owes, what, term)
            return owes.queries
        ctx.affine[term.get_id()] = term
        for name, text in agreed("affine_zero", ours, reference) if CHECK else ours():
            ctx.owe(name, text)
    affine_zero.__doc__, affine_zero.reference = original.__doc__, original
    return affine_zero


def adopt(home: dict) -> None:
    """Gives inductive.py, or a copy of it that some package has made for itself, the native `affine_zero`.  `home`: the names of the module"""
    old = home.get("affine_zero")
    if old is not None and "require_affine" in home and getattr(old, "__globals__", None) is home and _as_known("inductive.py"):
        home["affine_zero"] = _affine_zero_for(old)


# ---------------------------------------------------------------------------
# In place of model_check.py
# ---------------------------------------------------------------------------


def _sources(evaluator, places: Dict[str, int], undefined) -> Optional[List[int]]:
    """Where the native loop takes the value of each symbol from."""
    out: List[int] = []
    for name, _ in native.evaluator_shape(evaluator._native)[0]:
        if name in undefined:
            out.append(-1)
        elif name in places:
            out.append(places[name])
        elif name.startswith("load"):
            out.append(64 + int(name[4:]))
        else:
            return None
    return out


def _agree(mc, ins, model, machine, rng, trials: int) -> int:
    """How many of the next trials with this instruction agree, one after the other.  Then `rng` is where it is after those."""
    X, env = mc.X, model.env
    if (mc.Machine, mc.Model, mc._random_state, mc._aim) != mc._own or any(getattr(e, "_native", None) is None for e in (model.addresses, model.results)):
        return 0
    places = {name: i for i, name in enumerate([*X.GPR_NAMES, *(f"ymm{i}" for i in range(16)), *mc.STATUS])}
    undefined = {name for name, _ in env.undefined}
    first, second = _sources(model.addresses, places, undefined), _sources(model.results, places, undefined)
    if model.names != list(places) or first is None or second is None:
        return 0
    # what `_aim` finds out about the operand
    aim = (0, 1, 0, -1, 1, -1)
    if (not ins.is_ip_rel_memory_operand and ins.mnemonic != iced.Mnemonic.LEA
            and any(ins.op_kind(i) == iced.OpKind.MEMORY for i in range(ins.op_count))):
        base, index = (-1 if r == iced.Register.NONE else iced.RegisterExt.number(r) for r in (ins.memory_base, ins.memory_index))
        if index >= 0 and ins.memory_index == ins.memory_base:
            return 0
        aim = (1, X.mem_bytes(ins) if mc._needs_alignment(ins) else 1, ins.memory_displacement, index, ins.memory_index_scale, base)
    shape = [(n, align, 0) for _, n, align in env.loads] + [(n, align, 1) for _, n, align, _ in env.stores]
    version, words, gauss = rng.getstate()
    got = native.trials(model.addresses._native, first, model.results._native, second, shape, bool(undefined), aim,
                        (machine.base, machine.ctx, machine.data), words, trials)
    if got is None:
        return 0
    done, after = got[0], (version, got[1], gauss)
    if CHECK:
        old_mask = signal.pthread_sigmask(signal.SIG_BLOCK, mc._MASKED_SIGNALS)
        try:
            for trial in range(done):
                if wrong := _trial(mc, ins, model, machine, rng):
                    raise Differs(f"check_instructions: trial {trial} of {ins} agrees in Rust, not in Python: {wrong}")
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)
        if rng.getstate() != after:
            raise Differs(f"check_instructions: other random numbers for {ins}")
        STATS["compared"] += done
    rng.setstate(after)
    return done


def _trial(mc, ins, model, machine, rng, on_constants=False) -> List[str]:
    """One trial of `model_check.check_instructions`: what does not agree"""
    state = mc._random_state(rng)
    mc._aim(ins, state, rng, machine.data)
    memory = rng.randbytes(mc.PAGE)
    want, after = (mc.Model(ins, state) if on_constants else model).predict(state, memory, machine.data)
    got, stored = machine.run(state, memory)
    return [n for n, (v, k) in want.items() if (got[n] ^ v) & k] + ["memory"] * (stored != after)


def _speed_up(mc) -> None:
    """Gives a copy of `model_check.py` another `check_instructions`: that one, but the trials that agree are not done in Python."""
    if mc.PAGE != 4096 or tuple(mc.STATUS.items()) != (("CF", 0), ("PF", 2), ("AF", 4), ("ZF", 6), ("SF", 7), ("OF", 11)) or not _as_known("model_check.py"):
        return
    original = mc.check_instructions

    def check_instructions(encodings, trials=200, constant_trials=6, seed=0):
        rng, machine, formatter = random.Random(seed), mc.Machine(), iced.Formatter(iced.FormatterSyntax.INTEL)
        mismatches, tested, runs, conditions, seen = [], 0, 0, {}, set()
        try:
            for raw in encodings:
                raw = mc._relocate(raw, machine.ip, machine.data)
                ins = iced.Decoder(64, raw, ip=machine.ip).decode()
                if raw in seen or ins.mnemonic == iced.Mnemonic.NOP:
                    continue
                seen.add(raw)
                if ins.is_jcc_short_or_near:
                    conditions.setdefault(ins.condition_code, raw)
                if ins.flow_control != iced.FlowControl.NEXT:
                    continue
                machine.install(raw)
                general = mc.Model(ins)
                tested += 1
                done = _agree(mc, ins, general, machine, rng, trials)
                runs += done
                for trial in range(done, trials + constant_trials):
                    runs += 1
                    old_mask = signal.pthread_sigmask(signal.SIG_BLOCK, mc._MASKED_SIGNALS)
                    try:
                        wrong = _trial(mc, ins, general, machine, rng, trial >= trials)
                    finally:
                        signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)
                    if wrong:
                        mismatches.append((formatter.format(ins), ",".join(wrong)))
                        break
        finally:
            machine.close()
        # conditional jumps: 64 states each, nothing to gain
        rest = original(conditions.values(), trials, constant_trials, seed) if conditions else dict(instructions=0, runs=0, mismatches=[])
        return dict(instructions=tested + rest["instructions"], runs=runs + rest["runs"], mismatches=mismatches + rest["mismatches"])
    check_instructions.__doc__ = original.__doc__
    mc._own = mc.Machine, mc.Model, mc._random_state, mc._aim
    mc.check_instructions = check_instructions


class _Loader(SourceFileLoader):
    """Loads `model_check.py` for `binary_check.private`: the proofs of each package test their instructions with a copy of their own."""

    def exec_module(self, module):
        super().exec_module(module)
        _speed_up(module)


# ---------------------------------------------------------------------------
# Putting it there
# ---------------------------------------------------------------------------


def _everywhere(name: str, old, new) -> None:
    """In every module that has this name for it already.  One that comes later takes the new one."""
    for key, module in list(sys.modules.items()):
        if key.split(".")[0] == "z3" or key.startswith(("pare_", "evis_")):
            if vars(module).get(name) is old:
                setattr(module, name, new)


def _replace(name: str) -> None:
    """One function of z3-py or solver.py"""
    where, _, plain = name.rpartition(".")
    if CHECK and plain in ("__init__", "__del__"):           # what these do cannot be done twice
        return
    home = getattr(z.z3, where) if where else solver if name in OWN else z.z3
    old = ORIGINAL[name] = vars(home)[plain]
    new = native.replacement(name, old, home if where else None)
    if CHECK:
        ours = new

        def new(*args, **more):
            return agreed(name, ours, old, *args, **more)
        new.__name__, new.__qualname__ = plain, name
    if where:
        setattr(home, plain, new)
    else:
        _everywhere(plain, old, new)


def install() -> bool:
    """Once per process.  Is the native code in use?"""
    global CHECK
    said = mode()
    if said == "0" or native is not None:
        return native is not None
    changed = _changed("solver.py", "fast_reject.py", "z3.py") if said != "verify" else ""
    why = changed or _load()
    if why:
        if said == "verify":
            raise RuntimeError(f"EVIS_RUST_SYMEX=verify: {why}")
        if said == "1" or changed:
            print(f"EVIS_RUST_SYMEX=1: {why}. Python does it.", file=sys.stderr)
        return False
    CHECK = said == "verify"
    if CHECK:  # a call takes four frames instead of one, and solver.extract goes hundreds of levels deep
        sys.setrecursionlimit(max(sys.getrecursionlimit(), 20000))
    for name in native.replacements():
        _replace(name)
    for old, new in ((_Printer, Printer), (_Symbols, Symbols), (_Evaluator, Evaluator), (_FastEvaluator, FastEvaluator)):
        _everywhere(old.__name__, old, new)
    return True


def attach() -> None:
    """Called at the end of `x86sem.py`: model_check.py imports that.  The packages load a copy of it each, by its `__spec__`."""
    if native is None:
        return
    from . import model_check                    # with little in it, if this is the import that x86sem.py is loaded for.  Then only the copies are fast
    if not isinstance(model_check.__spec__.loader, _Loader):
        model_check.__spec__.loader = _Loader(model_check.__name__, model_check.__file__)
        if hasattr(model_check, "encodings_of"):
            _speed_up(model_check)


if __name__ == "__main__":
    print(f'SOURCES = "{sources()}"')
    print("REFERENCES = {" + ",\n              ".join(f'"{name}": "{reference(name)}"' for name in REFERENCES) + "}")

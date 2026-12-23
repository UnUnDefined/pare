"""The claims whose checkers have files of their own: mixers.py, varlen.py and float_laws.py. What they mean is written there.

They are plain data and stand here because hacks.py has to know them, and those three files import hacks.py.
"""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class MixerLaw:
    """mixers.py: carried values that are stirred together in lanes."""
    states: tuple = ()  # one dict per law: those of laws.py, and {"law": "mix", "states", "words", "steps", "out", "each"?}
    forms: tuple = ()
    bounds: tuple = ()
    cases: tuple = ()  # instead of the three above: dicts with `when`, `laws`, `forms` as in a PiecewiseLaw, and `reads`
    reads: dict = field(default_factory=dict)  # {"from": effect, "stride": formula, "at": [[effect, offset], ...]}


@dataclass(frozen=True)
class VarlenLaw:
    """varlen.py: turns that take a varying amount of data. One case is enough."""
    cases: tuple  # one dict each: `when` formulas that all hold, optional `laws` and `forms`
    names: tuple = ()  # formulas for values that are given a name first
    forms: tuple = ()  # ("v0", shorter formula for that name)
    readings: tuple = ()  # (node, shorter formula for it). Each may use the ones before.
    bounds: tuple = ()
    codes: tuple = ()  # {"loads", "more": [mask, value] or "starts": [limits], "cursor"?: carried value}
    parts: tuple = ()  # (number of the effect, claim about the region it runs)


@dataclass(frozen=True)
class FloatLaw:
    """float_laws.py: exact formulas over IEEE-754 operations.

    `states`: (number of the carried value, lanes). `outputs`: (what, i, j, lanes). Lanes are formulas for the bits of
    a value from the lowest up, usually one. Every carried value and every output the region has must be there."""
    states: tuple = ()
    outputs: tuple = ()


@dataclass(frozen=True)
class FloatNest:
    outer: FloatLaw
    parts: tuple = ()  # (number of the effect that runs a region, a claim that says all about that region)


@dataclass(frozen=True)
class FloatIdentity:
    node: int
    formula: tuple  # over any nodes of the region


@dataclass(frozen=True)
class FloatDeadGuard:
    what: str  # "exit", "effect" or "node"
    index: int
    value: int = 0  # what the condition always is
    invariants: tuple = ()  # (carried value, "not negative" or "not nan"): proved by induction and then used


@dataclass(frozen=True)
class FloatEqual:
    left: tuple
    right: tuple  # formulas over ("in", width, name)
    assume: tuple = ()  # formulas of one bit that hold


FLOATS = (FloatLaw, FloatNest, FloatIdentity, FloatDeadGuard, FloatEqual)
WHOLE = (MixerLaw, VarlenLaw, FloatLaw, FloatNest)  # about everything a region does
ALL = (MixerLaw, VarlenLaw, *FLOATS)


def gate(kind):
    """The one function that can prove a claim of this kind, or None if hacks.py can do it."""
    if kind in FLOATS:
        from . import float_laws
        return float_laws.verify_extra_claim
    if kind in (MixerLaw, VarlenLaw):
        from . import varlen
        return varlen.verify_extra_claim
    return None

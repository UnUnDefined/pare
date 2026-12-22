"""x86-64 target features: what an LLVM `target-features` string turns on.

LLVM does not always print the features a listed one implies, so the list has to
be closed under implication before it can answer "may this function use X".
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Set, Tuple

# feature -> what it implies, as in LLVM's X86.td, for the features Pare looks at.
IMPLIES: Dict[str, Tuple[str, ...]] = {
    "sse2": ("sse",), "sse3": ("sse2",), "ssse3": ("sse3",), "sse4.1": ("ssse3",),
    "sse4.2": ("sse4.1",), "avx": ("sse4.2",), "avx2": ("avx",), "gfni": ("sse2",),
    "pclmulqdq": ("sse2",), "vpclmulqdq": ("avx", "pclmulqdq"),
}
# One name per feature: rustc's.  LLVM prints the names on the left.
ALIASES = {"pclmul": "pclmulqdq", "bmi": "bmi1"}


def canonical(name: str) -> str:
    name = name.strip().lower()
    return ALIASES.get(name, name)


def implied(names: Iterable[str]) -> Set[str]:
    """`names` and everything they imply."""
    out: Set[str] = set()
    work = [canonical(n) for n in names]
    while work:
        name = work.pop()
        if name not in out:
            out.add(name)
            work.extend(IMPLIES.get(name, ()))
    return out


def enabled(raw: str, baseline: Iterable[str] = ()) -> Set[str]:
    """The features `raw` ("+a,-b,...") switches on over `baseline`, closed under implication.

    A `-f` anywhere wins, whatever the order, and takes with it every feature that
    implies `f`.  LLVM lets the last mention win; refusing in a contradictory list
    only loses an optimization.
    """
    on, off = {canonical(f) for f in baseline}, set()
    for token in raw.split(","):
        token = token.strip()
        if token[:1] in ("+", "-") and token[1:]:
            (on if token[0] == "+" else off).add(canonical(token[1:]))
    if "soft-float" in on:
        off.add("sse")
    return implied(f for f in on if not implied((f,)) & off)


def check_required_features(required: Iterable[str], available: Optional[Iterable[str]]) -> bool:
    """Every name in `required` is in `available`.  `None` means no restriction."""
    if available is None:
        return True
    have = {canonical(f) for f in available}
    return all(canonical(r) in have for r in required)

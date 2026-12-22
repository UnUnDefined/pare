r"""LLVM IR `c"..."` constants, decoded strictly.

LLVM's printer writes a printable byte as itself, a backslash as `\\` and every
other byte, the double quote included, as `\XX`.  Anything else in the literal means
this is not what the printer wrote, so it is an error and not a guess.
"""

from __future__ import annotations

import re
from typing import Optional

_TOKEN = re.compile(r'\\(?:(\\)|([0-9A-Fa-f]{2}))|([ !#-\[\]-~])')


def decode(text: str) -> bytes:
    """The bytes between the quotes of `c"text"`.  Raises ValueError on anything malformed."""
    out = bytearray()
    at = 0
    while at < len(text):
        m = _TOKEN.match(text, at)
        if m is None:
            raise ValueError(f'malformed c"..." literal at offset {at}: {text[at:at + 8]!r}')
        out.append(0x5C if m[1] else int(m[2], 16) if m[2] else ord(m[3]))
        at = m.end()
    return bytes(out)


def constant(text: str, size: int) -> Optional[bytes]:
    """`decode(text)` if it is well formed and has the declared size, else None: no constant."""
    try:
        raw = decode(text)
    except ValueError:
        return None
    return raw if len(raw) == size else None

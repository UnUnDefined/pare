"""One way to write an SMT-LIB2 text, so that comments and line breaks do not make two questions out of one.

What must hold for a cache: two texts that become the same bytes here are the same question to any solver. So nothing is ever renamed, sorted or left
out, and only three things are done, none of which changes what a text says:

  a comment becomes a blank
  blanks and line breaks in a row become one blank
  a blank after "(" or before ")" is dropped, and so are those at both ends

What stands in "..." or |...| stays as it is. Blanks are never put in where there was none: then two texts stay different, which only costs a hit.

A text about which readers might disagree is turned down (`NotCanonical`): a quote that does not end, a character that some take for a blank or for the
end of the text, and a comment with a carriage return or a character beyond ASCII in it, where it ends for some and goes on for others.

If tools/evis_accel has been built, its library does this, on texts that are long enough to be worth it. It says the same byte for byte. `in_python` is what
counts, and what is used without the library, with EVIS_NO_ACCEL=1, and for a text that is turned down.
"""
import ctypes
import functools
import hashlib
import os
import re
from pathlib import Path


class NotCanonical(ValueError):
    """This text is not kept, and its question is asked every time."""


_APART = re.compile(rb'"[^"]*"|\|[^|]*\||;[^\n]*')
_BLANKS = re.compile(rb"[ \t\r\n]+")
_ODD = re.compile(rb"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _plain(part):
    return _BLANKS.sub(b" ", part).replace(b"( ", b"(").replace(b" )", b")")


WORTH_IT = 256  # characters


@functools.lru_cache(None)
def _library():
    """The function of the library, or None. Loaded from its file, since evis_accel imports what imports this. It is never built from here, and one that is older
    than its source is not used."""
    here = Path(__file__).resolve().parents[1] / "evis_accel"
    file = Path(os.environ.get("EVIS_ACCEL_OUT") or here.parents[1] / "target/evis_accel/libevis_accel.so")
    try:
        if os.environ.get("EVIS_NO_ACCEL") == "1" or file.stat().st_mtime < max(f.stat().st_mtime for f in (here / "src").glob("*.rs")):
            return None
        f = ctypes.CDLL(str(file)).evis_canon_smt2_hash
    except (OSError, AttributeError, ValueError):
        return None
    p, n = ctypes.c_void_p, ctypes.c_size_t
    f.restype, f.argtypes = ctypes.c_int, [ctypes.c_char_p, n, p, n, p, p, p]
    return f


def _native(text, hashes):
    """(the bytes, SHA-256, BLAKE2b) from the library, or None if it has no answer. Then Python does it, and says what is wrong if anything is."""
    f = _library()
    if f is None:
        return None
    try:
        data = text.encode()
    except UnicodeEncodeError:
        return None
    out, size = ctypes.create_string_buffer(len(data)), ctypes.c_size_t()
    sha, b2b = (ctypes.create_string_buffer(32), ctypes.create_string_buffer(32)) if hashes else (None, None)
    if f(data, len(data), out, len(data), ctypes.byref(size), sha, b2b):
        return None
    return ctypes.string_at(out, size.value), sha and sha.raw.hex(), b2b and b2b.raw.hex()


def canonical_smt2(text):
    """The bytes that stand for this text (str)."""
    found = _native(text, False) if len(text) >= WORTH_IT else None
    return found[0] if found is not None else in_python(text)


def canonical_and_hashes(text):
    """The same bytes with their SHA-256 and their BLAKE2b (32 bytes), both as hex digits."""
    found = _native(text, True) if len(text) >= WORTH_IT else None
    if found is not None:
        return found
    words = in_python(text)
    return words, hashlib.sha256(words).hexdigest(), hashlib.blake2b(words, digest_size=32).hexdigest()


def in_python(text):
    """`canonical_smt2` without the library."""
    try:
        data = text.encode()
    except UnicodeEncodeError as e:
        raise NotCanonical(str(e)) from None
    if _ODD.search(data):
        raise NotCanonical("a control character")
    if b";" not in data and b'"' not in data and b"|" not in data:  # most texts. All blanks that are left are among those that split() knows
        return b" ".join(data.split()).replace(b"( ", b"(").replace(b" )", b")")
    out, plain, at = [], [], 0  # quoted parts and what is between them, comments already gone
    for m in _APART.finditer(data):
        plain.append(data[at:m.start()])
        at, found = m.end(), m.group()
        if found[:1] == b";":
            if b"\r" in found[:-1] or not found.isascii():
                raise NotCanonical("a comment that may end somewhere else")
            plain.append(b" ")
        else:
            out += [_plain(b"".join(plain)), found]
            plain = []
    plain.append(data[at:])
    out.append(_plain(b"".join(plain)))
    if any(b'"' in p or b"|" in p for p in out[::2]):
        raise NotCanonical("a quote that does not end")
    out[0], out[-1] = out[0].lstrip(b" "), out[-1].rstrip(b" ") if len(out) > 1 else out[-1].strip(b" ")
    return b"".join(out)

"""One way to write an SMT-LIB2 text, so that comments and line breaks do not make two questions out of one.

What must hold for a cache: two texts that become the same bytes here are the same question to any solver. So nothing is ever renamed, sorted or left
out, and only three things are done, none of which changes what a text says:

  a comment becomes a blank
  blanks and line breaks in a row become one blank
  a blank after "(" or before ")" is dropped, and so are those at both ends

What stands in "..." or |...| stays as it is. Blanks are never put in where there was none: then two texts stay different, which only costs a hit.

A text about which readers might disagree is turned down (`NotCanonical`): a quote that does not end, a character that some take for a blank or for the
end of the text, and a comment with a carriage return or a character beyond ASCII in it, where it ends for some and goes on for others.
"""
import re


class NotCanonical(ValueError):
    """This text is not kept, and its question is asked every time."""


_APART = re.compile(rb'"[^"]*"|\|[^|]*\||;[^\n]*')
_BLANKS = re.compile(rb"[ \t\r\n]+")
_ODD = re.compile(rb"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _plain(part):
    return _BLANKS.sub(b" ", part).replace(b"( ", b"(").replace(b" )", b")")


def canonical_smt2(text):
    """The bytes that stand for this text (str)."""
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

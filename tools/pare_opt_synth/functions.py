"""Functions with known answers: the 30 of report D1, sets of bytes, and what the census found in Train."""
import dataclasses

from . import program as P

B64 = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
B32 = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ234567"
HEX = b"0123456789abcdef"
ALNUM = frozenset(b"0123456789" + bytes(range(65, 91)) + bytes(range(97, 123)))


@dataclasses.dataclass(frozen=True)
class F:
    name: str
    table: bytes
    legal: int = P.ALL
    kind: str = "map"  # checked: a byte that is not legal ends the loop
    want: int = 0  # instructions in report D1, 0 if it has none
    source: str = "D1"


def table(f):
    return bytes(f(x) & 255 for x in range(256))


def bits(s):
    return sum(1 << x for x in set(s))


def value(chars, bad=255):
    return table(lambda x: chars.index(x) if x in chars else bad)


def hexval(bad=255):
    return table(lambda x: int(chr(x), 16) if x < 128 and chr(x) in "0123456789abcdefABCDEF" else bad)


HEXDIGITS = bits(b"0123456789abcdefABCDEF")


def _rot(x, n):
    return (x << n | x >> 8 - n) & 255


SBOX = table(lambda x: (lambda b: b ^ _rot(b, 1) ^ _rot(b, 2) ^ _rot(b, 3) ^ _rot(b, 4) ^ 0x63)(P.INVERSE[x]))
INVERSE_SBOX = bytes(SBOX.index(x) for x in range(256))


def _crc8(x):
    for _ in range(8):
        x = (x << 1 ^ (7 if x & 128 else 0)) & 255
    return x


def _permutation():
    p, s = list(range(256)), 0x1234567
    for i in range(255, 0, -1):
        s ^= s << 13 & (1 << 64) - 1
        s ^= s >> 7
        s ^= s << 17 & (1 << 64) - 1
        j = s % (i + 1)
        p[i], p[j] = p[j], p[i]
    return bytes(p)


def _rot13(x):
    return (x - 97 + 13) % 26 + 97 if 97 <= x <= 122 else (x - 65 + 13) % 26 + 65 if 65 <= x <= 90 else x


LOWER = table(lambda x: x + 32 if 65 <= x <= 90 else x)
UPPER = table(lambda x: x - 32 if 97 <= x <= 122 else x)

D1 = [
    F("hex digit of 0..15", table(lambda x: HEX[x & 15]), bits(range(16)), want=1),
    F("base32 char of 0..31", table(lambda x: B32[x & 31]), bits(range(32)), want=3),
    F("base64 char of 0..63", table(lambda x: B64[x & 63]), bits(range(64)), want=5),
    F("hex value, 255 if bad", hexval(), want=14),
    F("base32 value, 255 if bad", value(B32), want=18),
    F("base64 value, 255 if bad", value(B64), want=26),
    F("hex value, checked", hexval(), HEXDIGITS, "checked", 2),
    F("base32 value, checked", value(B32), bits(B32), "checked", 2),
    F("base64 value, checked", value(B64), bits(B64), "checked", 6),
    F("ASCII lower case", LOWER, want=4),
    F("ASCII upper case", UPPER, want=4),
    F("rot13", table(_rot13), want=14),
    F("bit reverse", table(lambda x: int(f"{x:08b}"[::-1], 2)), want=1),
    F("rotate by 3", table(lambda x: _rot(x, 3)), want=1),
    F("Gray code", table(lambda x: x ^ x >> 1), want=1),
    F("zigzag decode", table(lambda x: x >> 1 ^ -(x & 1)), want=1),
    F("DNA complement", table(lambda x: x ^ (4 if x & 2 else 21)), want=1),
    F("CRC-8 step", table(_crc8), want=1),
    F("AES S-box", SBOX, want=1),
    F("AES inverse S-box", INVERSE_SBOX, want=2),
    F("popcount", table(lambda x: x.bit_count()), want=6),
    F("leading zeros", table(lambda x: 8 - x.bit_length()), want=5),
    F("trailing zeros", table(lambda x: (x & -x).bit_length() - 1 if x else 8), want=6),
    F("parity", table(lambda x: x.bit_count() & 1), want=1),
    F("UTF-8 length", table(lambda x: 1 if x < 128 else 0 if x < 0xC0 else 2 if x < 0xE0 else 3 if x < 0xF0 else 4)),
    F("times 3", table(lambda x: 3 * x)),
    F("clamp to 16..235", table(lambda x: min(max(x, 16), 235)), want=2),
    F("add 40, saturate", table(lambda x: min(x + 40, 255)), want=1),
    F("gamma 1/2.2", table(lambda x: int(255 * (x / 255) ** (1 / 2.2) + 0.5)), want=58),
    F("random permutation", _permutation(), want=66),
]

TOKEN = bits(ALNUM | set(b"!#$%&'*+-.^_`|~"))

SETS = {  # sets of legal bytes, for the checkers
    "JSON white space": bits(b" \t\n\r"), "JSON structure": bits(b",:[]{}"), "digits": bits(b"0123456789"), "letters and digits": bits(ALNUM),
    "URL unreserved": bits(ALNUM | set(b"-_.~")), "no HTML escape": P.ALL ^ bits(b"<>&\"'"), "JSON string": P.ALL ^ bits([*range(32), 34, 92]),
    "HTTP token": TOKEN, "ASCII": bits(range(128)), "hex digits": HEXDIGITS, "base32": bits(B32), "base64": bits(B64),
}

# What the census found in Train, written down from the source of the crates. `test_pare_opt_synth.py` compares the tables with the ones
# that `capture.py` reads out of the contracts. ASCII upper case (num-bigint, calamine) and the DNA complement (fxread) are in D1. Together
# these are all functions of a map or of a checked map in Train.
_TOKEN = frozenset(b"!#$%&'*+-.^_`|~0123456789" + bytes(range(97, 123)))
TRAIN = [
    F("http HEADER_CHARS", table(lambda x: x if x in _TOKEN else x + 32 if 65 <= x <= 90 else 0), source="http/src/header/name.rs:1009"),
    F("http HEADER_CHARS_H2", table(lambda x: x if x in _TOKEN else 0), source="http/src/header/name.rs:1043"),
    F("num-bigint digit to ASCII", table(lambda x: x + 48 if x < 10 else x + 87), source="num-bigint/src/biguint/convert.rs:828"),
    F("calamine zip path", table(lambda x: 47 if x == 92 else LOWER[x]), source="calamine/src/utils.rs:534"),
    F("fxread fix", table(lambda x: x if x in b"ACGTNacgtn" else 78), source="fxread/src/record.rs:355"),
    F("fxread upper", table(lambda x: x & 0xDF), source="fxread/src/record.rs:367"),
    F("tiny-skia invert", table(lambda x: 255 - x), source="tiny-skia/src/mask.rs:368"),
    F("clap space to dash", table(lambda x: 45 if x == 32 else x), source="clap_builder/src/output/help_template.rs:281"),
    F("http METHOD_CHARS", P.IDENTITY, TOKEN, "checked", source="http/src/method.rs:427"),
    F("encoding_rs ASCII copy", P.IDENTITY, bits(range(128)), "checked", source="encoding_rs/src/ascii.rs:66, in calamine"),
]

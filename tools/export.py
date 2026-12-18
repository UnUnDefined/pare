#!/usr/bin/env python3
"""Compute the upstream kernel's bytes directly, before Rust compilation."""

import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import kernel
import proof


def export(upstream: Path) -> bytes:
    out = proof.ROOT / "target"
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as folder:
        project = Path(folder)
        proof.create(project, upstream, None)
        checker = upstream / "antt/target/release/antt"
        normal = subprocess.check_output(
            [checker, "nf", "--no-cache", "src/Export.antt", "octets"],
            cwd=project, encoding="utf8"
        )
    # Accept only the pinned checker's literal normal form of some (List Nat).
    text = "".join(normal.split())
    if not re.fullmatch(r"some\((?:[0-9]+∷)+\[\]\)", text):
        raise ValueError("unexpected AnTT normal form")
    code = bytes(map(int, re.findall(r"[0-9]+", text)))
    if len(code) != kernel.SIZE or hashlib.sha256(code).hexdigest() != kernel.DIGEST:
        raise ValueError("the Rattle encoding differs from the reviewed kernel")
    return code


def emit(code: bytes) -> str:
    # The existing file supplies just the symbol boilerplate, instruction
    # boundaries and comments. Every operand byte comes from Rattle.
    lines = (proof.ROOT / "kernels/add_scaled.s").read_text().splitlines()
    offset = 0
    for i, line in enumerate(lines):
        if line.startswith(".byte "):
            old, comment = line.split("#", 1)
            width = old.count(",") + 1
            values = ",".join(f"0x{x:02x}" for x in code[offset:offset + width])
            lines[i] = (".byte " + values).ljust(len(old)) + "#" + comment
            offset += width
    if offset != len(code):
        raise ValueError("instruction widths do not match")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rattle", type=Path)
    parser.add_argument("--raw", action="store_true", help="binary stdout instead of .s")
    args = parser.parse_args()
    try:
        payload = export(args.rattle.resolve())
        if args.raw:
            sys.stdout.buffer.write(payload)
        else:
            sys.stdout.write(emit(payload))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"Export failed: {error}")

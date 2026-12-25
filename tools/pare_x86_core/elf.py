"""Kernels as assembler input, and as bytes of a linked ELF file."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Dict, Iterator, Tuple, Union

from .solver import TOOLS


def assemble(symbol: str, asm: str) -> Tuple[bytes, Dict[str, int]]:
    """The `.text` bytes of Intel-syntax `asm`, and the offset of every label in it."""
    with tempfile.TemporaryDirectory() as td:
        obj, raw = Path(td) / "kernel.o", Path(td) / "kernel.bin"
        # Local labels are renamed so `nm` reports them; they never leave this object.
        text = (f".intel_syntax noprefix\n.text\n.globl {symbol}\n.type {symbol}, @function\n"
                f"{symbol}:\n" + asm.replace(".L", "L_") + "\n")
        subprocess.run(["as", "--64", "-o", str(obj)], input=text.encode(), check=True)
        relocations = subprocess.check_output(["objdump", "-r", str(obj)], text=True)
        if "R_X86_64" in relocations:
            raise ValueError("kernel is not position independent: " + relocations)
        subprocess.check_call(["objcopy", "-O", "binary", "--only-section=.text", str(obj), str(raw)])
        names = subprocess.check_output(["nm", "-n", "--defined-only", str(obj)], text=True)
        code = raw.read_bytes()
    offsets: Dict[str, int] = {}
    for line in names.splitlines():
        at, _, name = line.split()
        offsets[".L" + name[2:] if name.startswith("L_") else name] = int(at, 16)
    return code, offsets


def linked_symbols(binary: Union[str, Path], prefix: str) -> Iterator[Tuple[str, bytes]]:
    """(symbol, bytes) of every defined symbol of a linked ELF file that starts with `prefix`."""
    if TOOLS not in sys.path:
        sys.path.insert(0, TOOLS)
    import kernel as elf_file

    names = subprocess.check_output(["nm", "-S", "--defined-only", str(binary)], text=True)
    data = Path(binary).read_bytes()
    for line in names.splitlines():
        fields = line.split()
        if not fields or not fields[-1].startswith(prefix):
            continue
        if len(fields) != 4:
            raise ValueError(f"kernel symbol without a size: {line!r}")
        yield fields[-1], elf_file.extract(data, fields[-1].encode(), int(fields[1], 16)).code

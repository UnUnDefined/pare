"""Kernels as assembler input, as object files, and as bytes of a linked ELF file.

`assemble` turns kernel text into position-independent bytes, `embed` puts certified
bytes into a hidden weak COMDAT object and reads them back, and `audit` compares every
kernel symbol of a linked file with the certified bytes.  A kernel is any object with
`symbol`, `code_bytes` and `code_sha256`.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Callable, Dict, Iterator, Mapping, Tuple, Union

from .solver import TOOLS, digest

ALIGN_LOG2 = 5          # kernels load their own tables with 32-byte aligned moves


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


def global_asm(symbol: str, code: bytes) -> str:
    """The section that holds one kernel: hidden, weak, COMDAT, 32-byte aligned."""
    return "\n".join([
        f'.section .text.{symbol},"axG",@progbits,{symbol},comdat', f".p2align {ALIGN_LOG2}",
        f".weak {symbol}", f".hidden {symbol}", f".type {symbol},@function", f"{symbol}:",
        ".byte " + ",".join(map(str, code)), f".size {symbol},.-{symbol}"])


def rust_global_asm(k) -> str:
    """The kernel as a Rust `global_asm!` item, for stand-alone benchmarks."""
    return ('core::arch::global_asm!(r#"\n.text\n.p2align 5\n'
            f".globl {k.symbol}\n.hidden {k.symbol}\n.type {k.symbol}, @function\n{k.symbol}:\n"
            f".byte {', '.join(map(str, k.code_bytes))}\n.size {k.symbol}, .-{k.symbol}\n\"#);\n")


def embed(kernels: Mapping[str, object], path: Union[str, Path]) -> Path:
    """Write the object file and check that its sections hold exactly the kernels' bytes."""
    path = Path(path)
    for symbol, k in kernels.items():
        if k.symbol != symbol:
            raise ValueError(f"embed symbol mismatch: key={symbol!r} vs kernel={k.symbol!r}")
        if digest(k.code_bytes) != k.code_sha256:
            raise ValueError(f"kernel SHA-256 mismatch before embed for {symbol!r}")
    parts = ['.section .note.GNU-stack,"",@progbits']
    parts += [global_asm(symbol, k.code_bytes) for symbol, k in sorted(kernels.items())]
    subprocess.run(["as", "--64", "-o", str(path)], input=("\n".join(parts) + "\n").encode(),
                   check=True)
    with tempfile.TemporaryDirectory() as td:
        raw = Path(td) / "section.bin"
        for symbol, k in kernels.items():
            subprocess.run(["objcopy", "-O", "binary", "-j", ".text." + symbol, str(path), str(raw)],
                           check=True)
            if raw.read_bytes() != k.code_bytes:
                raise ValueError(f"embedded leaf bytes mismatch for {symbol!r}")
    return path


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


def audit(binary: Union[str, Path], prefix: str, what: str,
          resolve: Callable[[str, bytes], Tuple[object, Callable[[], dict]]],
          ) -> Iterator[Dict[str, object]]:
    """Evidence for every linked kernel.  `resolve` names the certified kernel and its proof.

    The bytes are compared first; the proof is only asked for once they agree.
    """
    for symbol, code in linked_symbols(binary, prefix):
        k, certify = resolve(symbol, code)
        if k.symbol != symbol or code != k.code_bytes or digest(code) != k.code_sha256:
            raise ValueError(f"unexpected linked {what} kernel bytes for {symbol!r}: "
                             "linked bytes differ from the certified kernel")
        yield dict(symbol=symbol, cert_key=symbol, bytes_len=len(code),
                   bytes_sha256=k.code_sha256, proof=certify())

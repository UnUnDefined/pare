"""Negative control. Directly check an altered byte list, bypassing the digest gate."""

from pathlib import Path
import subprocess
import sys
import tempfile

import kernel
import proof


def reject_mutant(elf, upstream):
    found = kernel.extract(elf.read_bytes())
    found.check()
    changed = bytearray(found.code)
    # Change mov eax,0 to mov eax,1. Never execute this input.
    if changed[10:15] != b"\xb8\x00\x00\x00\x00":
        raise ValueError("mutation site changed")
    changed[11] = 1
    checker = upstream / "antt/target/release/antt"
    with tempfile.TemporaryDirectory(dir=proof.ROOT / "target") as folder:
        project = Path(folder)
        proof.create(project, upstream, changed)
        result = subprocess.run(
            [checker, "check", "--no-cache", "src"], cwd=project, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        expected = "TypeMismatch: in `encoding`"
        if result.returncode != 1 or expected not in result.stdout:
            sys.exit("Expected rejection of the encoding proof. Got\n" + result.stdout)
        print(next(line for line in result.stdout.splitlines() if expected in line))


if __name__ == "__main__":
    reject_mutant(Path(sys.argv[1]), Path(sys.argv[2]).resolve())

"""Integration and adversarial tests. Run as a script in the pinned WSL venv.

PARE_OUT chooses the parent for the per-kernel artifacts. PARE_RATTLE may
point to another clean checkout at the same pinned revision.
"""

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import kernel
import pare_series_rattle as series

UPSTREAM = Path(os.environ.get("PARE_RATTLE", series.UPSTREAM)).resolve()


def output(kind):
    root = os.environ.get("PARE_OUT")
    return Path(root) / kind if root else None


def negative(out, name, changed, module, target):
    """Check the altered program without letting encoding mask a semantic failure.

    AnTT elaborates the replacement in isolation from the positive cache.
    Replay the *original* proof term against this one replacement in a
    throwaway directory for antt-core. Never execute the altered binary.
    """
    bins = UPSTREAM / "antt/target/release"
    theorem = "Bridge" if module == "Linked" else "Proof"
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        directory = Path(tmp)
        shutil.copyfile(out / "antt-project.json", directory / "antt-project.json")
        shutil.copytree(out / "src", directory / "src")
        (directory / f"src/{module}.antt").write_text(changed)
        cache = directory / "cache"
        run = subprocess.run(
            [bins / "antt", "check", "--no-advice", f"src/{theorem}.antt"],
            check=False,
            cwd=directory,
            env=dict(os.environ, ANTT_CACHE_DIR=str(cache)),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        (out / f"{name}.antt.log").write_text(run.stdout)
        error = re.search(
            rf"(TypeMismatch|TacticRefused|NoProofFound|RewriteNoOccurrence): .*?in `{target}`",
            run.stdout,
            re.DOTALL,
        )
        if run.returncode != 1 or not error:
            raise AssertionError(f"wrong rejection for {name}\n{run.stdout[:2000]}")
        terms = directory / "terms"
        terms.mkdir()
        for item in (out / "cache").glob("*.oantt"):
            if theorem == "Proof" and item.name == "Rattle.Bridge.oantt":
                continue
            if item.name == f"Rattle.{module}.oantt":
                item = cache / item.name
            os.link(item, terms / item.name)
        replay = subprocess.run(
            [bins / "antt-core", *series.CORE_ARGS, terms],
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        (out / f"{name}.antt-core.log").write_text(replay.stdout)
        if (
            replay.returncode != 1
            or f"Rattle.{theorem}.{target}" not in replay.stdout
            or "TypeMismatch" not in replay.stdout
        ):
            raise AssertionError(
                f"wrong core rejection for {name}\n{replay.stdout[:2000]}"
            )
        print(
            f"rejected {name}: antt {error[1]} in {target}, antt-core TypeMismatch in {target}"
        )


def mutate(out, name, before, after, target):
    path = out / "src/Code.antt"
    original = path.read_text()
    if original.count(before) != 1:
        raise AssertionError(f"mutation site changed: {before}")
    changed = original.replace(before, after)
    negative(out, name, changed, "Code", target)


def corrupt_elf(out, symbol, found):
    # Mutate the actual linked image before calling extract again.
    damaged = bytearray((out / "bench").read_bytes())
    damaged[found.offset + len(found.code) - 1] ^= 1
    code = kernel.extract(bytes(damaged), symbol.encode(), len(found.code)).code
    if code == found.code:
        raise AssertionError("mutation missed the symbol")
    negative(out, "elf-byte", series.linked_module(code), "Linked", "encoding")


def disassemble(out, symbol):
    text = subprocess.check_output(
        [
            "objdump",
            "-d",
            "-Mintel",
            "--no-show-raw-insn",
            f"--disassemble={symbol}",
            out / "bench",
        ],
        text=True,
    )
    if f"<{symbol}>:" not in text:
        raise AssertionError(f"missing {symbol}")
    (out / f"{symbol}.asm").write_text(text)
    return text


def benchmark(out):
    text = subprocess.check_output(["taskset", "-c", "0", out / "bench"], text=True)
    (out / "results.txt").write_text(text)
    print(text, end="")


class SeriesTest(unittest.TestCase):
    def test_series(self):
        for kind in series.KINDS:
            with self.subTest(kind=kind):
                out, found = series.synthesize(kind, UPSTREAM, output(kind))
                symbol = "pare_" + kind
                disassemble(out, symbol)
                native = disassemble(out, "native")
                jumps = re.findall(r"([0-9a-f]+):\s+j\w+\s+([0-9a-f]+)", native)
                loops = sum(int(dst, 16) < int(src, 16) for src, dst in jumps)
                print(f"{kind} native backward branches={loops}")
                if kind == "affine_sum":
                    mutate(out, "half", "shr r8 1", "shr r8 2", "implements")
                    mutate(
                        out, "parity", "or rdi (imm 1)", "or rdi (imm 0)", "implements"
                    )
                else:
                    mutate(out, "skip", "shr rdi 1", "shr rdi 2", "loop")
                    mutate(
                        out,
                        "square",
                        "imul rdx (reg rdx)",
                        "imul rdx (reg rcx)",
                        "loop",
                    )
                corrupt_elf(out, symbol, found)
                benchmark(out)


if __name__ == "__main__":
    unittest.main()

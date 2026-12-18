"""Replay two generated proofs, then try to break their arithmetic or encoding.

Run with python3 proof/synthesis/check.py /path/to/pinned/upstream
"""

from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from audit_synthesis import audit
import proof
import synth_rattle
import verify


SCALED = ["add", "dst", ["mul", "src", "k"]]
EXPRESSIONS = [
    [
        "add",
        ["sub", ["and", "dst", "k"], ["or", "src", 0xFFFFFFFF]],
        ["mul", ["xor", "src", 7], "dst"],
    ],
    [
        "max",
        ["min", ["shr", "dst", 5], "src"],
        ["sat_add", ["shl", "k", 37], ["sat_sub", "dst", 1]],
    ],
]


def must_reject(upstream, code, case, message):
    """Each control must fail the intended proof step, not parsing or module setup."""
    with tempfile.TemporaryDirectory(dir=proof.ROOT / "target") as folder:
        project = Path(folder)
        proof.create(project, upstream, code)
        if case in {"wide", "xmm", "last"}:
            synth_rattle.transform(project, SCALED, "rattle_compact")
        else:
            synth_rattle.transform(project, EXPRESSIONS[0])
        src = project / "src"
        if case == "bytes":
            module = "src/Bridge.antt"
        else:
            # Check the arithmetic alone. An encoding mismatch would mask an
            # insufficient contract or an unsound proof of an individual loop.
            module = "src/Proof.antt"
            spec = src / "assembly/specs"
            body = spec / ("Lib.antt" if case == "constant" else "AddScaled.antt")
            before, after = {
                "scalar": ("narrow (sub ", "narrow (add "),
                "vector": ("vpsub size32 ", "vpadd size32 "),
                "constant": ("4294967295", "4294967294"),
                "wide": ("indexed rdx rax size32 224", "indexed rdx rax size32 192"),
                "xmm": ("narrow (vpadd size32", "narrow (vpmull size32"),
                "last": ("narrow (imul rcx", "narrow (add rcx"),
            }[case]
            text = body.read_text(encoding="utf8")
            head, marker, text = (
                text.partition("∷ label last_one") if case == "last" else ("", "", text)
            )
            if text.count(before) != 1:
                raise AssertionError(f"mutation site changed for {case}")
            body.write_text(
                head + marker + text.replace(before, after), encoding="utf8"
            )
        run = subprocess.run(
            [upstream / "antt/target/release/antt", "check", "--no-cache", module],
            cwd=project,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        if run.returncode != 1 or message not in run.stdout:
            raise AssertionError(f"{case}: expected {message}, received\n{run.stdout}")
        print(f"Rejected {case} mutation in {module}")


def check_consumer(upstream):
    """Check the symbol again in an independent Rust application."""
    with tempfile.TemporaryDirectory(dir=proof.ROOT / "target") as temp:
        out = Path(temp) / "checked"
        subprocess.run(
            [
                "cargo",
                "simd-synthesize",
                "examples/synthesis",
                "--against-source",
                "--only",
                "saturating",
                "--rattle",
                upstream,
                "--require-rattle",
                "--out",
                out,
            ],
            cwd=proof.ROOT,
            check=True,
        )
        (out / "app.rs").write_text(
            """#[path="kernel-01/generated.rs"] mod generated;
fn main() {
    let mut dst = [1u32; 79];
    dst[0] = u32::MAX;
    let src = [3; 79];
    let update = generated::select(&dst, &src);
    generated::apply(&mut dst, &src, 2);
    update(&mut dst, &src, 1);
    assert_eq!(dst[0], u32::MAX);
    assert_eq!(dst[1..], [10; 78]);
}
"""
        )
        subprocess.run(["rustc", "--edition=2024", "-O", "app.rs"], cwd=out, check=True)
        audit(out, kernel="kernel-01", elf=out / "app", rattle=upstream)
        subprocess.run([out / "app"], cwd=out, check=True)


def main(upstream):
    (proof.ROOT / "target").mkdir(exist_ok=True)
    check_consumer(upstream)
    # Check the modified instructions against the unchanged map contract.
    # The encoding theorem is deliberately outside these three checks.
    compact = synth_rattle.encode(upstream, SCALED, "rattle_compact")
    must_reject(upstream, compact, "wide", "TacticRefused: in `by_wide`")
    must_reject(upstream, compact, "xmm", "TacticRefused: in `by_fours`")
    must_reject(upstream, compact, "last", "TacticRefused: in `by_last_one`")
    payloads = []
    for expr in EXPRESSIONS:
        code = synth_rattle.encode(upstream, expr)
        verify.replay(
            upstream, code, True, transform=lambda p: synth_rattle.transform(p, expr)
        )
        print(f"Both kernels checked {len(code)} bytes for {expr}")
        payloads.append(code)
    code = payloads[0]
    must_reject(upstream, code, "scalar", "TacticRefused: in `by_singles`")
    must_reject(upstream, code, "vector", "TacticRefused: in `by_blocks`")
    must_reject(upstream, code, "constant", "TacticRefused: in `by_singles`")
    must_reject(
        upstream,
        code[:-1] + bytes([code[-1] ^ 1]),
        "bytes",
        "TypeMismatch: in `encoding`",
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())

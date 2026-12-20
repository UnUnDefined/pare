"""Compile proved fold laws to Rust. An optional Rattle leaf implements only G."""

from __future__ import annotations

import json
import subprocess
from hashlib import sha256
from pathlib import Path

import kernel
import pare_ir_v2 as ir

ROOT = Path(__file__).resolve().parents[1]
METHODS = {
    "add": "wrapping_add",
    "sub": "wrapping_sub",
    "mul": "wrapping_mul",
    "sat_add": "saturating_add",
    "sat_sub": "saturating_sub",
    "min": "min",
    "max": "max",
}
BITS = {"and": "&", "or": "|", "xor": "^"}
# These are the generic binary reductions in the current store, not input loop patterns.
LEAVES = {"sat_add", "min", "max", "and", "or"}


def canonical(fn):
    """Bind variables by role and ABI order. Parameter spelling is irrelevant."""
    params = tuple(
        ir.Param(f"p{i}", ir.Role.SLICE if p["ty"] == "&[u32]" else ir.Role.VALUE)
        for i, p in enumerate(fn["params"])
    )
    slots = {p["name"]: slot.name for p, slot in zip(fn["params"], params)}
    env = {"acc": "state", "elem": slots[fn["slice"]]}
    if fn["invariant"] is not None:
        env["k"] = slots[fn["invariant"]]

    def bind(e):
        if isinstance(e, list):
            return e[0], bind(e[1]), bind(e[2])
        return env[e] if isinstance(e, str) else e

    body = ir.Reduce("state", slots.get(fn["init"], fn["init"]), bind(fn["step"]))
    return ir.LoopIR(ir.Scalar.U32, params, body)


def expression(e):
    if type(e) is int:
        return f"{e}u32"
    if isinstance(e, str):
        if e not in {"acc", "elem", "k", "a", "b"}:
            raise ValueError("unexpected variable")
        return e
    op, x, y = e
    left, right = expression(x), expression(y)
    if op in BITS:
        return f"({left} {BITS[op]} {right})"
    return f"{left}.{METHODS[op]}({right})"


def arguments(fn):
    roles = {fn["slice"]: "xs", fn["invariant"]: "k", fn["init"]: "seed"}
    return [roles[p["name"]] for p in fn["params"]]


def variants(laws, avx2):
    if laws["absorber"] is not None:
        yield "early"
    if laws["merge"]:
        yield "rust32"
        yield "rust256"
        if avx2 and laws["merge"] in LEAVES:
            yield "rattle256"


def make_leaf(op, folder, fast, key):
    """Use the existing emitter on a generic merge primitive. Verify the exact choice."""
    name = "fold_" + key
    source = folder / "primitive.rs"
    source.write_text(f"""pub fn {name}(xs: &[u32], seed: u32) -> u32 {{
    let mut a = seed;
    for &b in xs {{ a = {expression([op, "a", "b"])}; }}
    a
}}
""")
    out = folder / "primitive"
    subprocess.run([fast, source, "--out", out], check=True, stdout=subprocess.PIPE)
    lock = json.loads((out / "pare.lock.json").read_text())
    (record,) = lock["kernels"]
    if (
        record["canonical_ir"] != "reduce:" + op
        or record["gate"] != "promoted_rattle"
        or record["function"] != name
        or record["axioms"]
    ):
        raise ValueError("unexpected merge implementation")
    code = (out / f"{name}.rs").read_bytes()
    if record["emitted_sha256"] != sha256(code).hexdigest():
        raise ValueError("changed Rattle wrapper")
    return code.decode(), record


def verify_leaf(exe, record):
    symbol = record["symbol"] + "__" + record["function"]
    data = kernel.extract(exe.read_bytes(), symbol.encode(), record["bytes"])
    if sha256(data.code).hexdigest() != record["bytes_sha256"]:
        raise ValueError("linked merge symbol differs from its stored bytes")
    return {
        "symbol": symbol,
        "bytes": len(data.code),
        "sha256": record["bytes_sha256"],
        "statement": record["bridge_sha256"],
        "scope": "merge primitive only",
    }


def render(fn, laws, variant, leaf=None):
    """Return a self-contained module with the same public signature and parameter order."""
    if variant == "native":
        return fn["source"] + "\n"
    signature = ", ".join(f"{arg}: {p['ty']}" for arg, p in zip(arguments(fn), fn["params"]))
    init = "seed" if isinstance(fn["init"], str) else expression(fn["init"])
    stop = laws["absorber"]
    stop_test = "" if stop is None else f"\n        if acc == {expression(stop)} {{ break; }}"
    step = expression(fn["step"])
    if variant == "early":
        loop = "for &elem in xs {"
        prefix = ""
    else:
        if variant == "rattle256":
            code, record = leaf
            prefix = "mod primitive {\n" + code + "\n}\n"
            # One element initializes the reduction, leaving 256 for the vector body.
            combine = f"primitive::{record['function']}(&part[1..], part[0])"
            size = 257
        else:
            prefix = ""
            size = {"rust32": 32, "rust256": 256}[variant]
            merge = expression([laws["merge"], "a", "b"])
            combine = f"part.iter().copied().reduce(|a, b| {merge}).unwrap()"
        loop = f"for part in xs.chunks({size}) {{\n        let elem = {combine};"
    return f"""// Pare discovery. Z3 checked scalar laws. The wrapper and source mapping remain trusted.
{prefix}mod original {{
{fn["source"]}
}}
pub fn {fn["name"]}({signature}) -> u32 {{
    if xs.len() < 1024 {{
        return original::{fn["name"]}({", ".join(arguments(fn))});
    }}
    let mut acc = {init};
    {loop}
        acc = {step};{stop_test}
    }}
    acc
}}
"""


def harness(fn, cases, steady):
    initial, invariant, item = steady or (0, 0, 0xFFFFFFFF)
    body = [
        "#![allow(unused_variables, dead_code, unused_parens)]",
        f"const STEADY: (u32,u32,u32) = ({initial},{invariant},{item});",
        (ROOT / "tools/fold_driver.rs").read_text(),
    ]
    choices = []
    for case in cases:
        body.append(f'#[path="{case}.rs"] mod m_{case};')
        args = ", ".join(arguments(fn))
        choices.append(f'    ("{case}", |xs, seed, k| m_{case}::{fn["name"]}({args})),')
    return "\n".join(
        [
            *body,
            "type Kernel = fn(&[u32], u32, u32) -> u32;",
            "static CASES: &[(&str, Kernel)] = &[",
            *choices,
            "];",
            "",
        ]
    )

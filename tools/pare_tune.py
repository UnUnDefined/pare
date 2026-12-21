#!/usr/bin/env python3
"""Rank Rattle candidates with uiCA, then compare the exact linked bytes on CPU 0.

Run python3 tools/pare_tune.py --out target/tune for the Wave 7 families.
Use --verify to prove the measured Wave 7 finalists. To promote them,
python3 tools/pare_wave7_rattle.py export --out target/wave7 remeasures
and rebuilds from source. No saved report can authorize a certificate.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

import iced_x86 as x86

import kernel
import pare_series_rattle as shared
import pare_wave3_rattle as wave3
import pare_wave4_rattle as wave4

ROOT = wave3.ROOT
UICA = Path("/home/micah/work/pare-ood/ext_tools/uiCA/uiCA.py")
ARCHS = ("RKL", "SKL", "ICL")
LENGTHS = (8, 16, 24, 31, 32, 40, 48, 64, 256, 1024, 4096, 16384, 65536, 4194304)


@dataclass(frozen=True)
class Candidate:
    name: str
    code: bytes
    stride: int

    @property
    def sha256(self):
        return hashlib.sha256(self.code).hexdigest()


def assemble(ops):
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        shared.project(shared.UPSTREAM, d, {"Code": shared.code_module(ops), "Export": shared.EXPORT})
        return wave3.fp.assemble(d)


def loop(code, stride):
    """Locate the conditional back edge advancing by stride, excluding cleanup loops."""
    insns = list(x86.Decoder(64, code))
    if any(i.is_invalid for i in insns):
        raise ValueError("invalid x86")
    starts = {i.ip for i in insns}
    for branch in insns:
        if not branch.is_jcc_short_or_near:
            continue
        start = branch.near_branch_target
        if start >= branch.ip or start not in starts:
            continue
        body = [i for i in insns if start <= i.ip <= branch.ip]
        if any(
            i.mnemonic == x86.Mnemonic.ADD
            and i.op1_kind in (x86.OpKind.IMMEDIATE8TO64, x86.OpKind.IMMEDIATE32TO64)
            and i.immediate(1) == stride
            for i in body
        ):
            return start, code[start : branch.next_ip]
    raise ValueError(f"missing {stride}-byte loop")


def predict(candidate, arch):
    start, body = loop(candidate.code, candidate.stride)
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "loop.bin"
        trace = raw.with_suffix(".json")
        raw.write_bytes(body)
        tp = float(
            subprocess.check_output(
                [
                    sys.executable,
                    UICA,
                    raw,
                    "-raw",
                    "-arch",
                    arch,
                    "-TPonly",
                    "-alignmentOffset",
                    str(start % 64),
                    "-json",
                    trace,
                ],
                text=True,
            )
        )
        sim = json.loads(trace.read_text())
    if (
        not math.isfinite(tp)
        or tp <= 0
        or sim["parameters"]["mode"] != "loop"
        or sim["parameters"]["uArchName"] != arch
    ):
        raise ValueError("invalid uiCA prediction")
    # Exclude fill/drain. Count actual dispatched micro-ops per steady-state
    # iteration using the simulator's round IDs, including fused branches.
    dispatch = [(u["rnd"], port) for c in sim["cycles"] for port, u in c.get("dispatched", {}).items()]
    rounds = max(r for r, _ in dispatch)
    lo, hi = rounds // 4, rounds * 3 // 4
    ports = Counter(p for r, p in dispatch if lo <= r < hi)
    if not ports or hi <= lo:
        raise ValueError("missing port trace")
    return dict(
        cycles=tp,
        cycles_per_32=tp * 32 / candidate.stride,
        uops_per_iter={p: round(n / (hi - lo), 3) for p, n in sorted(ports.items())},
    )


def model(candidate):
    start, body = loop(candidate.code, candidate.stride)
    return dict(
        name=candidate.name,
        sha256=candidate.sha256,
        stride=candidate.stride,
        offset=start,
        loop_hex=body.hex(),
        uica={arch: predict(candidate, arch) for arch in ARCHS},
    )


def bench(root, candidates, abi, harness, rounds):
    """Link 64-byte aligned leaves into one image, then run alternating pairs."""
    names = {f"leaf{i}": c.code for i, c in enumerate(candidates)}
    asm = wave3.scans.rust_module(names).removeprefix(wave3.scans.RUST_API)
    declarations = "".join(f"fn {s}{wave3.signature(abi)};\n" for s in names)
    code = (
        asm
        + 'unsafe extern "C" {\n'
        + declarations
        + "}\n"
        + (ROOT / "tools/wave3_bench.rs").read_text()
        + harness.replace("@LEAVES@", ", ".join(names))
        .replace("@ROUNDS@", str(rounds))
        .replace("@LENGTHS@", ", ".join(map(str, LENGTHS)))
    )
    subprocess.run(
        [*wave3.FLAGS, "-Awarnings", "-o", "timing", "-"], cwd=root, input=code, text=True, check=True
    )
    elf = (root / "timing").read_bytes()
    for symbol, raw in names.items():
        found = kernel.extract(elf, symbol.encode(), len(raw))
        if found.address % 64 or found.code != raw:
            raise ValueError("benchmark ELF differs from candidate")
    log = subprocess.check_output(["taskset", "-c", "0", "./timing"], cwd=root, text=True)
    (root / "samples.txt").write_text(log)
    measured = {c.name: {} for c in candidates[1:]}
    scalar = {}
    for line in log.splitlines():
        i, n, *samples = line.split()
        pairs = [list(map(float, s.split(","))) for s in samples]
        if len(pairs) != rounds or any(
            len(p) != 2 or not all(math.isfinite(x) and x > 0 for x in p) for p in pairs
        ):
            raise ValueError("bad paired measurements")
        med = statistics.median
        index = int(i.removeprefix("s"))
        if not 0 < index < len(candidates):
            raise ValueError("unexpected candidate")
        name = candidates[index].name
        rows = scalar.setdefault(name, {}) if i.startswith("s") else measured[name]
        if int(n) in rows or int(n) not in LENGTHS:
            raise ValueError("duplicate or unexpected length")
        rows[int(n)] = dict(
            before=int(n) / med(a for a, _ in pairs),
            after=int(n) / med(b for _, b in pairs),
            speedup=med(a / b for a, b in pairs),
            wins=sum(a > b for a, b in pairs),
        )
    if any(set(m) != set(LENGTHS) for m in measured.values()) or any(
        set(m) != set(LENGTHS[:4]) for m in scalar.values()
    ):
        raise ValueError("incomplete measurements")
    return measured, scalar


def tune(root, candidates, abi, harness, rounds=21, top=None, required=LENGTHS):
    if len(candidates) < 2 or len(set(c.name for c in candidates)) != len(candidates):
        raise ValueError("need a baseline and distinct challenger names")
    if rounds < 3 or (top is not None and top < 1):
        raise ValueError("need at least three rounds and one challenger")
    root.mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(max_workers=4) as pool:
        models = list(pool.map(model, candidates))
    ranking = sorted(range(1, len(models)), key=lambda i: models[i]["uica"]["RKL"]["cycles_per_32"])
    selected = [candidates[i] for i in [0, *ranking[:top]]]
    times, scalar = bench(root, selected, abi, harness, rounds)
    cpu = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    report = dict(
        cpu=0,
        processor=cpu,
        rounds=rounds,
        baseline=candidates[0].name,
        candidates=models,
        paired=times,
        required=list(required),
        scalar=scalar,
        ranked=[candidates[i].name for i in ranking],
    )
    report["gains"] = {
        name: statistics.geometric_mean(r["speedup"] for r in rows.values()) for name, rows in times.items()
    }
    qualifying = [name for name in times if improves(report, name, required)]
    report["hardware_choice"] = max(qualifying, key=report["gains"].get, default=report["baseline"])
    (root / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "# " + root.name,
        "",
        f"The hardware rule selected **{report['hardware_choice']}**.",
        "",
        "Each candidate must beat the baseline at the required lengths. "
        "Outside those sizes, a paired sign test rejects slowdowns at p < 0.01. "
        "The highest geometric mean of paired speedups wins among qualifying candidates. "
        "The baseline stays if none qualify.",
        "",
        "Required input sizes (bytes) " + ", ".join(map(str, required)),
        "",
        "Cycles per iteration and RKL dispatch pressure",
        "",
        "|Candidate|Bytes/iter|RKL|SKL|ICL|RKL cycles/32 B|RKL µops per port|",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for item in models:
        u = item["uica"]
        ports = " ".join(f"{p}={v:.2f}" for p, v in u["RKL"]["uops_per_iter"].items())
        lines.append(
            f"|{item['name']}|{item['stride']}|"
            + "".join(f"{u[a]['cycles']:.2f}|" for a in ARCHS)
            + f"{u['RKL']['cycles_per_32']:.2f}|{ports}|"
        )
    lines += [
        "",
        f"{cpu}, CPU 0, {rounds} alternating pairs, GB/s on repeated aligned inputs",
        "",
        f"|Candidate|Bytes|{candidates[0].name}|Candidate GB/s|Median ratio|Wins|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, rows in times.items():
        for n, t in rows.items():
            lines.append(f"|{name}|{n}|{t['before']:.2f}|{t['after']:.2f}|{t['speedup']:.3f}|{t['wins']}|")
    if scalar:
        lines += [
            "",
            "Scalar table comparison",
            "",
            "|Candidate|Bytes|Scalar GB/s|Candidate GB/s|Median ratio|",
            "|---|---:|---:|---:|---:|",
        ]
        for name, rows in scalar.items():
            for n, t in rows.items():
                lines.append(f"|{name}|{n}|{t['before']:.2f}|{t['after']:.2f}|{t['speedup']:.3f}|")
    (root / "report.md").write_text("\n".join(lines) + "\n")
    return report


def improves(report, name, required=LENGTHS):
    """Require positive median gains at target lengths and reject evidence of a
    slowdown elsewhere (one-sided paired sign test, p < 0.01). The default
    policy, used for a strict comparison, requires every length to win.
    """
    rows = report["paired"][name]
    n = report["rounds"]
    if set(rows) != set(LENGTHS) or not set(required).issubset(rows) or n < 3 or report["cpu"] != 0:
        return False
    for size, row in rows.items():
        if not 0 <= row["wins"] <= n or not math.isfinite(row["speedup"]) or row["speedup"] <= 0:
            return False
        if size in required and row["speedup"] <= 1:
            return False
        if row["speedup"] < 1:
            p = sum(math.comb(n, i) for i in range(row["wins"] + 1)) / 2**n
            if p < 0.01:
                return False
    return True


def certify(root, family, kind, factory, candidate):
    """Build a fresh proof, object and native test. Never import a result from a report.

    Wave 4's verifier replays semantic mutations with the byte theorem excluded
    and tests a separate ELF mutation against the encoding theorem. Harvest
    checks the linked image, object, source, checker hashes and all three logs
    for each rejection. Bind that result to the exact timed blob here.
    """
    edits = list(factory.mutations(kind))
    if len({name for name, *_ in edits}) != len(edits) or len({(a, b) for _, _, a, b in edits if a != b}) < 8:
        raise ValueError("need eight distinct semantic controls")
    wave4.verify(root, family, kind, factory)
    directory = root / kind
    cert = wave4.harvest(directory, family, kind, factory)
    meta = json.loads((directory / "verification.json").read_text())
    if (
        cert["bytes_sha256"] != candidate.sha256
        or cert["bytes_hex"] != candidate.code.hex()
        or cert["axioms"] != []
        or len(meta["controls"]) != len(edits) + 1
        or cert["antt_sha256"] != "8c618d405cd4e29b3361215f5a753d8efbc207cee8b44ddf6f44396640abc692"
        or cert["antt_core_sha256"] != "07241d4bc08dd594f9d24d0646826a98d1ddaaa26446ed61cb20d95763942238"
    ):
        raise ValueError(f"verification does not cover {candidate.name}")
    return cert


def record_proof(root, cert, proof_dir):
    """Annotate a measurement *after* checking the proof for those exact bytes."""
    path = root / "report.json"
    report = json.loads(path.read_text())
    meta = json.loads((proof_dir / "verification.json").read_text())
    digest = cert["bytes_sha256"]
    if meta["symbol_sha256"] != digest or meta["bridge_statement"] != cert["bridge_sha256"]:
        raise ValueError("proof differs from verified certificate")
    (name,) = [m["name"] for m in report["candidates"] if m["sha256"] == digest]
    if name != report["baseline"] and name not in report["paired"]:
        raise ValueError("proved candidate was not timed")
    report["verified"] = dict(
        name=name,
        sha256=digest,
        bridge_sha256=cert["bridge_sha256"],
        axioms=cert["axioms"],
        rejected=[c["name"] for c in meta["controls"]],
    )
    path.write_text(json.dumps(report, indent=2) + "\n")
    with (root / "report.md").open("a") as md:
        md.write(
            f"\n**{name}** passed AnTT and both core kernels with zero axioms. "
            f"All {len(meta['controls'])} mutation controls were rejected.\n\n"
            f"Verified SHA-256 `{digest}`\n"
        )


def family_candidates(variants):
    def build(v):
        name, stride, ops = v
        return Candidate(name, assemble(ops), stride)

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(build, variants))


def main():
    import pare_wave7_rattle as wave

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "target/tune")
    parser.add_argument("--rounds", type=int, default=21)
    parser.add_argument("--top", type=int)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="replay the proof for each timed Wave 7 finalist and audit against the archive",
    )
    parser.add_argument("--kind", choices=wave.FAMILIES, action="append")
    args = parser.parse_args()
    if args.rounds < 3 or (args.top is not None and args.top < 1):
        parser.error("need at least three rounds and one challenger")
    for kind in args.kind or wave.FAMILIES:
        family = family_candidates(wave.variants(kind))
        report = tune(
            args.out / kind,
            family,
            wave.abi(kind),
            wave.timing(kind),
            args.rounds,
            args.top,
            wave.required(kind),
        )
        print(kind, "hardware choice", report["hardware_choice"], flush=True)
        if args.verify and kind in wave.SELECTED:
            name = wave.SELECTED[kind]
            if name != report["baseline"] and name not in report["paired"]:
                raise ValueError(f"{kind} finalist {name} was excluded by --top")
            blob = next(c for c in family if c.name == name)
            cert = wave.verify(args.out.resolve() / "proofs", kind, blob)
            if cert != wave.archive.checked()["bytes:" + kind]:
                raise ValueError(f"store mismatch for {kind}")
            record_proof(args.out / kind, cert, args.out / "proofs" / kind)


if __name__ == "__main__":
    main()

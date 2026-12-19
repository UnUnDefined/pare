#!/usr/bin/env python3
"""Recompute synthesis results without running any code from the archive."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from audit import require
import optimize as opt
import proof
import synth_codegen as gen
import specialize
import synth_rattle
import synth_smt
from synthesize import ASSEMBLY_FORMS, COLUMNS, digest, direct_modes, evidence, linked
import verify


def metrics(folder, run, meta, label, direct):
    cases = opt.workload(run["sizes"], run["layouts"])
    if "src" not in meta["ir"]["order"]:
        cases = sorted({(n, 0, d) for n, _, d in cases})
    training, pairs = (4, 6) if run["quick"] else (6, 12)
    choices = meta["choices"]
    if run["require_rattle"]:
        choices = [name for name in choices if name in gen.RATTLE_VARIANTS]
    jobs = dict.fromkeys(cases, choices)
    ranking = opt.read_scores(folder / "train.csv", jobs, training)
    leaders = {k: max(choices, key=lambda op: ranking[k, op]) for k in cases}
    trained = opt.train(jobs, ranking, training)
    pooled = run.get("specialize", False)
    dispatch = (
        specialize.pooled(cases, ranking, training, choices) if pooled else trained
    )
    policies = {"dispatch": dispatch, "cached": trained}
    for stage in ("confirm", "validate"):
        jobs = {
            key: [mode for mode, table in policies.items() if key in table]
            for key in sorted(set(dispatch) | set(trained))
        }
        scores = opt.read_scores(folder / f"{stage}.csv", jobs, pairs)
        policies = {
            mode: specialize.pooled(table, scores, pairs)
            if pooled and mode == "dispatch"
            else opt.validate(table, scores, pairs, mode)
            for mode, table in policies.items()
        }
    for mode, field in (("dispatch", "picks"), ("cached", "cached_picks")):
        selected = [[*k, name] for k, name in sorted(policies[mode].items())]
        require(selected == meta[field], f"{label} {mode} policy differs")
    modes = {
        k: {"best_simd": leaders[k], "dispatch": "dispatch", "cached": "cached"}
        for k in cases
    }
    for table in modes.values():
        table.update((name, name) for name in direct)
    jobs = {k: dict.fromkeys(table.values()) for k, table in modes.items()}
    scores = opt.read_scores(folder / "holdout.csv", jobs, pairs)
    for key, table in modes.items():
        for mode, op in table.items():
            ratio, wins = score = scores[key, op]
            actual = policies[mode].get(key, "reference") if mode in policies else op
            if actual == "reference":
                result = "fallback"
            else:
                passed = key[0] and opt.passes(score, pairs, 1.1)
                result = "win" if passed else "unconfirmed"
            yield [
                label,
                *map(str, key),
                mode,
                actual,
                f"{ratio:.6f}",
                str(wins),
                str(pairs),
                result,
                evidence(actual, meta["smt"], key[0]),
            ]


def smt(folder, meta, replay):
    if meta["smt"] is not None:
        files = ["lane.smt2", *(f"bounds-{n}.smt2" for n in (4, 8, 16, 32))]
        expected = [
            {"file": name, "status": "unsat", "sha256": digest(folder / name)}
            for name in files
        ]
        require(meta["smt"]["obligations"] == expected, "SMT evidence differs")
    if replay:
        with tempfile.TemporaryDirectory() as scratch:
            synth_smt.prove(meta["ir"]["expr"], meta["plan"], Path(scratch))
        print(f"{folder.name} passed fresh Z3 lane and bounds checks.")


def assembly(folder, meta, elf, upstream, variant="rattle"):
    expr, info = meta["ir"]["expr"], meta[variant]
    name = gen.symbol(expr, variant)
    require(
        info["symbol"] == name and info["revision"] == proof.REV,
        "wrong Rattle identity",
    )
    for key in ("checker_sha256", "core_sha256"):
        require(re.fullmatch("[0-9a-f]{64}", info[key]), f"bad {key}")
    # Only read decimal byte literals. Proof replay regenerates the entire
    # project from the validated expression and trusted upstream sources.
    module = (folder / "generated.rs").read_text()
    block = re.findall(
        rf"^{name}:\n((?:\.byte [0-9,]+\n)+)\.size {name},", module, re.MULTILINE
    )
    require(len(block) == 1, "missing or ambiguous assembly body")
    lines = [line.removeprefix(".byte ") for line in block[0].splitlines()]
    code = bytes(map(int, ",".join(lines).split(",")))
    require(
        len(code) == info["bytes"] and sha256(code).hexdigest() == info["sha256"],
        "generated assembly differs",
    )
    trial = folder / "trial"
    if trial.is_file():
        require(
            linked(trial, expr, code, variant).items() <= info.items(),
            f"{variant} trial symbol differs",
        )
    consumer = linked(elf, expr, code, variant) if elf else None
    if consumer:
        print(json.dumps(consumer, indent=2))
    if upstream:
        verify.replay(
            upstream.resolve(),
            code,
            True,
            lambda p: synth_rattle.transform(p, expr, variant),
        )
        target = elf or (trial if trial.is_file() else None)
        if target:
            expected = consumer if elf else info
            require(
                linked(target, expr, code, variant).items() <= expected.items(),
                "ELF changed during proof",
            )
        print(
            f"Both AnTT checkers passed for {name} in {target or folder / 'generated.rs'}."
        )
    return consumer


def audit(folder, kernel=None, elf=None, rattle=None, prove=False, variant=None):
    run = json.loads((folder / "run.json").read_text())
    entries = run["kernels"]
    require(entries and not run["errors"], "empty or incomplete synthesis run")
    require(
        kernel is None or any(e["directory"] == kernel for e in entries),
        "unknown kernel",
    )
    require(not elf or kernel, "--elf needs --kernel")
    tuned = "cases" in run
    rows, checked = [], 0
    for i, entry in enumerate(entries, 1):
        label = entry["function"]
        dest = folder / f"kernel-{i:02}"
        require(dest.name == entry["directory"], "unexpected kernel directory")
        path = dest / "kernel.json"
        require(digest(path) == entry["metadata_sha256"], f"{label} metadata differs")
        meta = json.loads(path.read_text())
        require(label in (meta["function"], f"{meta['function']} #{i}"), "name differs")
        require(
            digest(dest / "generated.rs") == meta["module_sha256"],
            f"{label} module differs",
        )
        gen.validate(meta["ir"])
        require(meta["plan"] == gen.lower(meta["ir"]["expr"]), "lowering differs")
        choices = meta["choices"]
        variants = tuple(v for v in gen.RATTLE_VARIANTS if meta.get(v) is not None)
        specialized = run.get("specialize", False)
        if specialized:
            require(
                tuned
                and meta.get("fixed_lengths")
                == specialize.lengths(opt.workload(run["sizes"], run["layouts"])),
                "specialization lengths differ",
            )
        if specialized or "rattle_scheduled" in variants:
            require(
                run.get("tiny_limit") == gen.TINY_LIMIT, "tiny path boundary differs"
            )
        direct = direct_modes(variants, specialized)
        require(
            choices
            and len(set(choices)) == len(choices)
            and (not variants or variants in ASSEMBLY_FORMS.values())
            and set(direct) <= set(choices) <= {*gen.CANDIDATES, *direct},
            "invalid candidate list",
        )
        require(
            variants or not run["require_rattle"], "missing required Rattle candidate"
        )
        require(
            meta["initial_check"]["operations"] == len(choices) + 3,
            "test coverage differs",
        )
        require(
            tuned == ("picks" in meta) == (dest / "train.csv").exists(),
            "inconsistent tuning status",
        )
        if tuned:
            rows.extend(metrics(dest, run, meta, label, direct))
            require(meta["final_check"] == meta["initial_check"], "test counts differ")
        trial = dest / "trial"
        trial_hash = meta["trial_sha256"]
        if trial.is_file():
            require(digest(trial) == trial_hash, f"{label} trial differs")
        if tuned:
            require(meta["holdout_elf"] == trial_hash, "holdout executable differs")
        active = kernel is None or kernel == dest.name
        smt(dest, meta, active and prove)
        consumer_hashes = set()
        for name in variants:
            require(
                meta[name]["elf_sha256"] == trial_hash,
                f"{name} proof executable differs",
            )
            # The selector narrows consumer and proof checks only. Always audit
            # every assembly body in the archive and any saved trial.
            selected = active and (variant is None or variant == name)
            consumer = assembly(dest, meta, selected and elf, selected and rattle, name)
            if consumer:
                consumer_hashes.add(consumer["elf_sha256"])
            checked += selected
        require(len(consumer_hashes) <= 1, "ELF changed between variant checks")
    require(
        checked or not (elf or rattle or variant), "no Rattle symbol for this selection"
    )
    summary = folder / "summary.csv"
    require(tuned == summary.exists(), "inconsistent summary status")
    if tuned:
        with summary.open() as stream:
            require(list(csv.reader(stream)) == [COLUMNS, *rows], "summary differs")
        dispatch = [row for row in rows if row[4] == "dispatch"]
        wins = sum(row[9] == "win" for row in dispatch)
        require(
            len(dispatch) == run["cases"] and wins == run["dispatch_wins"],
            "dispatch counts differ",
        )
        print(
            f"Recomputed policy and summary match. Dispatch wins {wins}/{len(dispatch)}."
        )
    print(f"Checked {len(entries)} kernel archives. No saved executable was run.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="output from --synthesize")
    parser.add_argument("--kernel", help="limit optional checks to e.g. kernel-01")
    parser.add_argument(
        "--variant",
        choices=gen.RATTLE_VARIANTS,
        help="limit consumer and AnTT checks to one variant (default: all present)",
    )
    parser.add_argument(
        "--elf", type=Path, help="check this consumer's --kernel symbol"
    )
    parser.add_argument(
        "--rattle", type=Path, help="replay with a trusted Rattle checkout"
    )
    parser.add_argument(
        "--prove", action="store_true", help="recheck IR and bounds with Z3"
    )
    audit(**vars(parser.parse_args()))


if __name__ == "__main__":
    try:
        main()
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        RuntimeError,
        OverflowError,
        csv.Error,
        subprocess.CalledProcessError,
    ) as exc:
        sys.exit(f"Audit stopped: {exc}")

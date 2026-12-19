"""Synthesize, test and benchmark new transforms from the scanner's typed IR."""

import contextlib
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter

import kernel
import proof
import synth_codegen as gen
import specialize
import synth_rattle
import synth_smt
import verify

ROOT = proof.ROOT
FLAGS = ["-C", "opt-level=3", "-C", "target-cpu=native"]
ASSEMBLY_FORMS = {
    "original": ("rattle",),
    "compact": ("rattle_compact",),
    "both": ("rattle", "rattle_compact"),
    "scheduled": ("rattle_scheduled",),
    "compare": ("rattle_compact", "rattle_scheduled"),
}
COLUMNS = [
    "function",
    "elements",
    "src_mod64",
    "dst_mod64",
    "mode",
    "operation",
    "speedup",
    "wins",
    "pairs",
    "outcome",
    "evidence",
]


def arguments(parser):
    group = parser.add_argument_group("SIMD synthesis")
    group.add_argument(
        "--synthesize",
        action="store_true",
        help="generate and test new SIMD kernels from discovered u32 expressions",
    )
    group.add_argument(
        "--specialize",
        action="store_true",
        help="specialize short lengths, tune large layouts, and try aligned stores",
    )
    group.add_argument(
        "--only",
        action="append",
        metavar="FUNCTION",
        help="limit synthesis to a named function (repeatable)",
    )
    group.add_argument(
        "--prove",
        action="store_true",
        help="require Z3 lane and index checks (z3-solver)",
    )
    group.add_argument(
        "--rattle-variant",
        choices=tuple(ASSEMBLY_FORMS),
        help="generate original and compact with both, compact and scheduled with compare "
        "(default both with --tune, compact otherwise). Scheduled also tests a tiny Rust path",
    )
    group.add_argument(
        "--require-rattle",
        action="store_true",
        help="require a Rattle implementation for every selected expression and restrict policy to it or native Rust",
    )
    group.add_argument(
        "--against-source",
        action="store_true",
        help="compile and execute trusted standalone Rust source as the reference",
    )


def validate_options(parser, args):
    if not args.synthesize:
        if (
            args.only
            or args.specialize
            or args.prove
            or args.require_rattle
            or args.rattle_variant
            or args.against_source
        ):
            parser.error("synthesis options require --synthesize")
        return
    if not args.discover:
        parser.error("--synthesize requires --discover PATH")
    if args.experimental:
        parser.error("synthesis generates its own kernels. Omit --experimental")
    if args.rattle_variant and not args.rattle:
        parser.error("--rattle-variant needs --rattle PATH")
    if args.require_rattle and not args.rattle:
        parser.error("--require-rattle needs --rattle PATH")
    if args.specialize and not args.tune:
        parser.error("--specialize needs --tune")
    if not args.tune and (
        args.quick
        or args.require_all
        or args.sizes != parser.get_default("sizes")
        or args.layouts != parser.get_default("layouts")
    ):
        parser.error("benchmark options need --tune")


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def source_module(row, source):
    if not source:
        return ""
    # Explicit trust is required even if the function looks pure. A Rust file
    # can load other modules, evaluate macros or define initialization code.
    if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", row["function"]):
        raise ValueError(
            "--against-source requires a public top-level function in a standalone file"
        )
    return f"#[allow(dead_code)] #[path={json.dumps(str(source), ensure_ascii=False)}] mod original;\n"


def glue(row, choices, original):
    ir = row["ir"]
    call = ", ".join(ir["order"])
    baseline = (
        f"super::original::{row['function']}({call})"
        if original
        else "reference" + gen.CALL
    )
    check = "" if "src" in ir["order"] else "assert_eq!(dst.len(),src.len());"
    # The worker uses a fixed signature. When no source exists, keep its
    # dummy input outside the generated API, including on the timed path.
    table = []
    for name in [*choices, "dispatch"]:
        if name == "dispatch" or check:
            invoke = f"apply({call})" if name == "dispatch" else name + gen.CALL
            table.append(f'("{name}",|dst,src,k|{{ {check} {invoke} }}),')
        else:
            table.append(f'("{name}",{name}),')
    inputs = "dst,src" if "src" in ir["order"] else "dst"
    table.append(f'("cached",|dst,src,k|{{ {check} select({inputs})({call}) }}),')
    alias = f"pub fn scalar({gen.ARGS}){{ {check} {baseline} }}"
    if ir["order"] == ["dst", "src", "k"]:
        alias = (
            f"pub(super) use super::original::{row['function']} as scalar;"
            if original
            else "pub(super) use reference as scalar;"
        )
    return f"""
include!("module.rs");
{alias}
pub fn cached(dst:&[u32],src:&[u32])->super::Op {{ choose(dst,src) }}
pub fn oracle(dst:u32,src:u32,k:u32)->u32{{ ({gen.scalar(ir["expr"], True)}) as u32 }}
pub const CHOICES:&[(&str,super::Op)] = &[{"".join(table)}];
"""


def linked(elf, expr, code, variant="rattle"):
    name = gen.symbol(expr, variant)
    image = elf.read_bytes()
    found = kernel.extract(image, name.encode(), len(code))
    if found.code != code:
        raise ValueError("post-link Rattle body changed")
    return {
        "symbol": name,
        "bytes": len(code),
        "offset": found.offset,
        "sha256": sha256(code).hexdigest(),
        "elf_sha256": sha256(image).hexdigest(),
    }


def replay(upstream, expr, code, out, variant="rattle"):
    if variant != "rattle":
        out = out / variant.removeprefix("rattle_")
        out.mkdir()
    with (out / "checkers.log").open("w") as log, contextlib.redirect_stderr(log):
        checks = verify.replay(
            upstream,
            code,
            True,
            transform=lambda project: synth_rattle.transform(project, expr, variant),
        )
    # Preserve the instantiated contract, instructions, theorem and proof.
    with tempfile.TemporaryDirectory() as scratch:
        project = Path(scratch)
        proof.create(project, upstream, code)
        synth_rattle.transform(project, expr, variant)
        shutil.copytree(project / "src", out / "antt")
    return {"revision": proof.REV, **checks}


class Trial:
    def __init__(self, row, work, source, choices, plan, code, sizes=None):
        self.sizes = sizes
        self.work = work
        self.ir = row["ir"]
        self.plan = plan
        self.code = code
        self.elf = work / "trial"
        driver = (ROOT / "tools/synth_driver.rs").read_text()
        (work / "driver.rs").write_text(driver + "\n" + source_module(row, source))
        (work / "generated.rs").write_text(glue(row, choices, source))
        self.previous = None

    def build(self, picks, cached=None):
        module = gen.module(self.ir, self.plan, self.code, picks, cached, self.sizes)
        if self.previous == module:
            return
        self.previous = module
        (self.work / "module.rs").write_text(module)
        if shutil.which("rustfmt"):
            subprocess.run(
                ["rustfmt", "--edition", "2021", "module.rs"], cwd=self.work, check=True
            )
        subprocess.run(
            [
                "rustc",
                "--edition=2021",
                *FLAGS,
                "-Aunused_parens",
                "-Aunused_variables",
                "driver.rs",
                "-o",
                self.elf,
            ],
            cwd=self.work,
            check=True,
        )
        for variant, stream in self.code.items():
            linked(self.elf, self.ir["expr"], stream, variant)

    def check(self):
        return json.loads(subprocess.check_output([self.elf, "check"]))


def evidence(name, checked, elements):
    if name == "reference":
        return "Rust fallback"
    if name == "peeled":
        return (
            "Rust prefix + AnTT suffix"
            if elements >= specialize.MAX_WORDS
            else "AnTT model + encoding"
        )
    if name == "specialized" and elements < gen.TINY_LIMIT and elements != 8:
        return "inline Rust + differential tests"
    if name == "hybrid":
        if elements < gen.TINY_LIMIT:
            return "inline Rust + differential tests"
        name = "rattle_scheduled"
    if name in gen.RATTLE_VARIANTS:
        return "AnTT model + encoding"
    return "Z3 lane + bounds" if checked else "differential tests"


def direct_modes(variants, specialized=False):
    """Measure every assembly form and its controls, even under --require-rattle."""
    direct = list(variants)
    if "rattle_compact" in variants or "rattle_scheduled" in variants:
        direct.append("compact")
    if "rattle_scheduled" in variants:
        direct.append("hybrid")
    if specialized:
        direct.extend(specialize.candidates(variants))
        if "compact" not in direct:
            direct.append("compact")
    return direct


def tune(trial, choices, cases, out, args, label, meta):
    import optimize as opt

    train_pairs, pairs, us = (4, 6, 100) if args.quick else (6, 12, 1000)

    def measure(jobs, stage):
        meta[stage + "_elf"] = digest(trial.elf)
        return opt.measure(
            trial.elf,
            jobs,
            stage,
            train_pairs if stage == "train" else pairs,
            us // 2 if stage == "train" else us,
            out,
            argv=("bench",),
        )

    jobs = {key: choices for key in cases}
    ranking = measure(jobs, "train")
    # Even when all candidates lose, evaluate the training leader on fresh data.
    leaders = {k: max(choices, key=lambda name: ranking[k, name]) for k in cases}
    picks = opt.train(jobs, ranking, train_pairs)
    # A call that loses with a per-use lookup may still win when the
    # caller can amortize it. Validate these independently on fresh batches.
    cached = picks
    if args.specialize:
        picks = specialize.pooled(cases, ranking, train_pairs, choices)
    for stage in ("confirm", "validate"):
        trial.build(picks, cached)
        jobs = {key: ["dispatch"] for key in picks}
        for key in cached:
            jobs.setdefault(key, []).append("cached")
        scores = measure(jobs, stage)
        picks = (
            specialize.pooled(picks, scores, pairs)
            if args.specialize
            else opt.validate(picks, scores, pairs, "dispatch")
        )
        cached = opt.validate(cached, scores, pairs, "cached")
    trial.build(picks, cached)
    meta["picks"] = [[*key, name] for key, name in sorted(picks.items())]
    meta["cached_picks"] = [[*key, name] for key, name in sorted(cached.items())]
    policies = {"dispatch": picks, "cached": cached}
    meta["final_check"] = trial.check()
    direct = direct_modes(trial.code, args.specialize)
    jobs = {
        k: list(dict.fromkeys([leaders[k], "dispatch", "cached", *direct]))
        for k in cases
    }
    scores = measure(jobs, "holdout")
    rows = []
    for key in cases:
        modes = {"best_simd": leaders[key], "dispatch": "dispatch", "cached": "cached"}
        modes.update((name, name) for name in direct)
        for mode, op in modes.items():
            ratio, count = scores[key, op]
            actual = policies[mode].get(key, "reference") if mode in policies else op
            outcome = (
                "fallback"
                if actual == "reference"
                else (
                    "win"
                    if key[0] and opt.passes((ratio, count), pairs, 1.1)
                    else "unconfirmed"
                )
            )
            rows.append(
                [
                    label,
                    *key,
                    mode,
                    actual,
                    f"{ratio:.6f}",
                    count,
                    pairs,
                    outcome,
                    evidence(actual, args.prove, key[0]),
                ]
            )
    return rows


def generate(row, report, args, out, choices, cases, label):
    ir = row["ir"]
    expr = ir["expr"]
    gen.validate(ir)
    plan = gen.lower(expr)
    source = Path(report["root"]) / row["file"]
    meta = {
        "file": row["file"],
        "line": row["line"],
        "function": row["function"],
        "source_sha256": digest(source),
        "ir": ir,
        "plan": plan,
        "smt": None,
        "rattle": None,
    }
    if args.prove:
        meta["smt"] = synth_smt.prove(expr, plan, out)
    code = {}
    if args.rattle:
        upstream = args.rattle.resolve()
        if "src" in ir["order"] and synth_rattle.supports(expr):
            selection = args.rattle_variant or ("both" if args.tune else "compact")
            for variant in ASSEMBLY_FORMS[selection]:
                print(f"{label}: generating {variant} assembly", file=sys.stderr)
                code[variant] = synth_rattle.encode(upstream, expr, variant)
        elif args.require_rattle:
            raise ValueError("outside Rattle backend support")
        else:
            meta["rattle_skipped"] = (
                "expression or call signature outside Rattle backend support"
            )
            print(
                f"{label}: Rattle backend unsupported, generating Rust intrinsics only",
                file=sys.stderr,
            )
    available = [*choices, *code]
    if "rattle_scheduled" in code:
        available.append("hybrid")
    if args.specialize:
        available.extend(specialize.candidates(code))
        meta["fixed_lengths"] = specialize.lengths(cases)
    if "src" not in ir["order"]:
        cases = sorted({(n, 0, d) for n, _, d in cases})
    with tempfile.TemporaryDirectory(dir=ROOT / "target") as folder:
        trial = Trial(
            row,
            Path(folder),
            source if args.against_source else None,
            available,
            plan,
            code,
            meta.get("fixed_lengths"),
        )
        trial.build(None)
        # Every assembly body passes both checkers before the first execution.
        # Trial.build rechecks all bytes on every subsequent link.
        for variant, stream in code.items():
            meta[variant] = replay(upstream, expr, stream, out, variant)
        meta["choices"] = available
        meta["initial_check"] = trial.check()
        rows = []
        if args.tune:
            rows = tune(
                trial,
                list(code) if args.require_rattle else available,
                cases,
                out,
                args,
                label,
                meta,
            )
        for variant, stream in code.items():
            meta[variant].update(linked(trial.elf, expr, stream, variant))
        if meta["source_sha256"] != digest(source):
            raise ValueError("source changed during synthesis")
        meta["trial_sha256"] = digest(trial.elf)
        if args.keep_elf:
            shutil.copy2(trial.elf, out / "trial")
        if shutil.which("objdump"):
            with (out / "disassembly.txt").open("w") as listing:
                dump_text = subprocess.check_output(
                    ["objdump", "-Cd", "-Mintel", trial.elf], text=True
                )
                for block in dump_text.split("\n\n"):
                    first = block.partition("\n")[0]
                    if any(
                        x in first
                        for x in ("::generated::", "::original::", "<bridge_synth_")
                    ):
                        print(block + "\n", file=listing)
        module = out / "generated.rs"
        shutil.copyfile(trial.work / "module.rs", module)
        meta["module_sha256"] = digest(module)
    dump(out / "kernel.json", meta)
    return rows


def run(args, report, out):
    import optimize as opt

    rows = []
    found = [
        r
        for r in report["loops"]
        if r["ir"] and (not args.only or r["function"] in args.only)
    ]
    if not found:
        report["synthesis"] = {
            "message": "No supported loop matched the requested selection."
        }
        return 1
    missing = set(args.only or []) - {row["function"] for row in found}
    if missing:
        report["synthesis"] = {
            "message": "No supported loop for " + ", ".join(sorted(missing))
        }
        return 1
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise ValueError("native synthesis testing needs x86-64 Linux")
    flags = (
        Path("/proc/cpuinfo").read_text().split("flags", 1)[1].splitlines()[0].split()
    )
    if "avx2" not in flags:
        raise ValueError("synthesis testing needs AVX2")
    choices = [
        name for name in gen.CANDIDATES if name != "avx512" or "avx512f" in flags
    ]
    cases = opt.workload(args.sizes, args.layouts) if args.tune else []
    (ROOT / "target").mkdir(exist_ok=True)
    info = {
        "cpu": next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        "flags": " ".join(FLAGS),
        "rustc": subprocess.check_output(["rustc", "-Vv"], text=True),
        "quick": args.quick,
        "require_rattle": args.require_rattle,
        "sizes": args.sizes,
        "layouts": args.layouts,
        "affinity": sorted(os.sched_getaffinity(0)),
        "baseline": "original Rust" if args.against_source else "reconstructed Rust",
        "kernels": [],
        "errors": [],
    }
    if args.specialize:
        info["specialize"] = True
    if args.specialize or args.rattle_variant in ("scheduled", "compare"):
        info["tiny_limit"] = gen.TINY_LIMIT
    counts = Counter(row["function"] for row in found)
    for i, row in enumerate(found):
        label = row["function"]
        if counts[label] > 1:
            label += f" #{i + 1}"
        dest = out / f"kernel-{i + 1:02}"
        dest.mkdir()
        print(f"Generating {label} in {dest.name}", file=sys.stderr)
        try:
            with contextlib.redirect_stdout(sys.stderr):
                results = generate(row, report, args, dest, choices, cases, label)
            rows.extend(results)
            info["kernels"].append(
                {
                    "function": label,
                    "directory": dest.name,
                    "metadata_sha256": digest(dest / "kernel.json"),
                }
            )
            ir = row["ir"]
            names = [ir["scale" if role == "k" else role] for role in ir["order"]]
            row["synthesis_call"] = f"generated::apply({', '.join(names)});"
            row["synthesis_status"] = f"Tested {dest.name}/generated.rs"
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            info["errors"].append({"function": label, "error": str(exc)})
            row["synthesis_status"] = f"Rejected: {exc}"
            print(label, row["synthesis_status"], file=sys.stderr)
    if rows:
        with (out / "summary.csv").open("w", newline="") as file:
            table = csv.writer(file, lineterminator="\n")
            table.writerow(COLUMNS)
            table.writerows(rows)
        dispatch = [r for r in rows if r[4] == "dispatch"]
        info["dispatch_wins"] = sum(r[9] == "win" for r in dispatch)
        info["cases"] = len(dispatch)
    dump(out / "run.json", info)
    if rows:
        from synth_chart import render

        render(out)
        modes = {row[4] for row in rows}
        if {"rattle_compact", "rattle"} <= modes:
            import compact_chart

            compact_chart.render(out)
        if {"rattle_compact", "rattle_scheduled"} <= modes:
            import scheduled_chart

            scheduled_chart.render(out)
    message = f"Generated and tested {len(info['kernels'])} of {len(found)} eligible transforms."
    if rows:
        message += f" Dispatch wins {info['dispatch_wins']}/{info['cases']}."
    report["synthesis"] = {
        "message": message,
        "kernels": info["kernels"],
        "errors": info["errors"],
    }
    if info["errors"]:
        return 1
    return 2 if args.require_all and info["dispatch_wins"] != info["cases"] else 0

"""Train-50 sweep: rewrite every harvested module and compile every rewritten one.

Data-split hygiene.  Only `train25_harvest` and `train50_extra_harvest` are walked,
by name.  A path that mentions a validation or sealed directory raises before it
is opened.

    python3 -m pare_x86_codec_opt.census --out sweep.json [--jobs N] [--keep DIR]

For each module with at least one proved site the rewritten IR is written out and
given to `pare-llvm compile-ll --verify` (`LLVMVerifyModule` plus code generation).
"""

from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Tuple

HARVESTS = (Path("/home/micah/work/pare-ood/train25_harvest"),
            Path("/home/micah/work/pare-ood/train50_extra_harvest"))
FORBIDDEN = ("val_targets", "val16_harvest", "sealed_test", "heldout")
PARE_LLVM = Path(__file__).resolve().parents[2] / "target" / "release" / "pare-llvm"


def train_only(path: Path) -> None:
    text = str(path)
    if any(word in text for word in FORBIDDEN):
        raise PermissionError(f"data-split violation: {text}")
    if not any(text.startswith(str(root) + os.sep) or text == str(root) for root in HARVESTS):
        raise PermissionError(f"not a Train-50 harvest path: {text}")


def modules() -> List[Tuple[str, Path]]:
    found = []
    for root in HARVESTS:
        train_only(root)
        for crate in sorted(p for p in root.iterdir() if p.is_dir()):
            for directory, _, names in os.walk(crate):
                for name in sorted(names):
                    if name.endswith(".ll"):
                        path = Path(directory) / name
                        train_only(path)
                        found.append((crate.name, path))
    return found


def one(job: Tuple[str, str, Optional[str]]) -> Dict[str, object]:
    crate, path, keep = job
    from . import ir_rewrite

    start = time.perf_counter()
    record: Dict[str, object] = dict(crate=crate, file=path, sites=[], rejected={}, verify=None)
    try:
        text = Path(path).read_text(errors="replace")
    except OSError as exc:
        record["error"] = f"read: {exc}"
        return record
    try:
        new_text, sites, kernels, rejected = ir_rewrite.rewrite(text)
    except Exception as exc:                     # a crash is a finding, not a pass
        record["error"] = f"rewrite: {type(exc).__name__}: {str(exc)[:300]}"
        return record
    record["rejected"] = dict(rejected)
    record["sites"] = [{k: v for k, v in s.items() if k != "transcript_sha256"} for s in sites]
    record["seconds"] = round(time.perf_counter() - start, 2)
    if not sites:
        return record
    tag = hashlib.sha256(path.encode()).hexdigest()[:12]
    with tempfile.TemporaryDirectory() as td:
        base = Path(keep) if keep else Path(td)
        base.mkdir(parents=True, exist_ok=True)
        out_ll = base / f"{crate}-{tag}.co.ll"
        out_ll.write_text(new_text)
        done = subprocess.run([str(PARE_LLVM), "compile-ll", str(out_ll), "--verify", "-o",
                               str(base / f"{crate}-{tag}.co.o")], capture_output=True, text=True)
        record["verify"] = done.returncode == 0
        if done.returncode:
            record["verify_error"] = (done.stdout + done.stderr)[-400:]
        # The unmodified module through the same tool, so a refusal is attributable.
        if done.returncode:
            base_ll = base / f"{crate}-{tag}.orig.ll"
            base_ll.write_text(text)
            orig = subprocess.run([str(PARE_LLVM), "compile-ll", str(base_ll), "--verify", "-o",
                                   str(base / f"{crate}-{tag}.orig.o")], capture_output=True)
            record["original_verifies"] = orig.returncode == 0
    return record


def sweep(jobs: int, keep: Optional[str]) -> Dict[str, object]:
    todo = [(crate, str(path), keep) for crate, path in modules()]
    start = time.perf_counter()
    records = []
    with concurrent.futures.ProcessPoolExecutor(jobs) as pool:
        for record in pool.map(one, todo, chunksize=4):
            records.append(record)
    by_family: Counter = Counter()
    by_crate: Dict[str, Counter] = {}
    rejected: Counter = Counter()
    for r in records:
        rejected.update(r["rejected"])
        for site in r["sites"]:
            by_family[site["family"]] += 1
            by_crate.setdefault(r["crate"], Counter())[site["family"]] += 1
    rewritten = [r for r in records if r["sites"]]
    return dict(
        modules=len(records), crates=len({r["crate"] for r in records}),
        modules_rewritten=len(rewritten), sites=sum(by_family.values()),
        by_family=dict(by_family), by_crate={c: dict(v) for c, v in sorted(by_crate.items())},
        verify_pass=sum(1 for r in rewritten if r["verify"]),
        verify_fail=[dict(crate=r["crate"], file=r["file"], error=r.get("verify_error"),
                          original_verifies=r.get("original_verifies"))
                     for r in rewritten if not r["verify"]],
        errors=[dict(crate=r["crate"], file=r["file"], error=r["error"])
                for r in records if r.get("error")],
        rejected=dict(rejected.most_common()),
        seconds=round(time.perf_counter() - start, 1),
        sites_detail=[dict(crate=r["crate"], file=os.path.basename(r["file"]), **s)
                      for r in rewritten for s in r["sites"]],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--keep", default=None)
    args = parser.parse_args()
    report = sweep(args.jobs, args.keep)
    Path(args.out).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    brief = {k: report[k] for k in ("modules", "crates", "modules_rewritten", "sites", "by_family",
                                    "by_crate", "verify_pass", "seconds")}
    print(json.dumps(brief, indent=2))
    print("verify failures:", len(report["verify_fail"]), "errors:", len(report["errors"]))


if __name__ == "__main__":
    sys.exit(main())

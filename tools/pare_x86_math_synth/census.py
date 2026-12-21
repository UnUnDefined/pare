"""Train-50 full 50-crate LLVM-23 IR census for wide-math, CRC/GF(2), and integer dot loops.

STRICT ML DATA-SPLIT HYGIENE:
  Scans ONLY `train25_harvest` and `train50_extra_harvest`.
  Explicitly refuses any path containing `val_targets`, `val16_harvest`,
  `sealed_test`, or `sealed_test_v2`.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .ir_lifter import (
    DetectedMathLoop,
    ExtractedCrcTable,
    detect_all_math_loops_from_llvm_ir,
)

TRAIN50_HARVEST_DIRS = (
    Path("/home/micah/work/pare-ood/train25_harvest"),
    Path("/home/micah/work/pare-ood/train50_extra_harvest"),
)

_FORBIDDEN_SEGMENTS = ("val_targets", "val16_harvest", "sealed_test", "sealed_test_v2")


def _assert_train_only(path: Path) -> None:
    s = str(path)
    for bad in _FORBIDDEN_SEGMENTS:
        if bad in s:
            raise PermissionError(f"ML data-split hygiene violation: forbidden path {s!r}")


@dataclass
class CensusReport:
    total_ll_files: int
    total_crates_scanned: int
    family_counts: Dict[str, int]
    table_counts_by_poly: Dict[str, int]
    extracted_polynomials: List[Dict[str, object]]
    per_crate_hits: Dict[str, Dict[str, int]]
    sample_loops: Dict[str, List[Dict[str, object]]] = field(default_factory=dict)


def run_train50_census(
    harvest_dirs: Sequence[Path] = TRAIN50_HARVEST_DIRS,
) -> CensusReport:
    """Scan all harvested Train-50 LLVM-23 IR files across all 50 Train crates."""
    ll_files: List[Tuple[str, Path]] = []
    crates_seen = set()

    for root_dir in harvest_dirs:
        _assert_train_only(root_dir)
        if not root_dir.is_dir():
            continue
        for entry in sorted(root_dir.iterdir()):
            if not entry.is_dir():
                continue
            _assert_train_only(entry)
            crate = entry.name
            crates_seen.add(crate)
            for dirpath, _, filenames in os.walk(entry):
                for fn in sorted(filenames):
                    if fn.endswith(".ll"):
                        p = Path(dirpath) / fn
                        _assert_train_only(p)
                        ll_files.append((crate, p))

    family_counts: Counter = Counter()
    table_poly_counts: Counter = Counter()
    poly_details: Dict[Tuple[int, bool, int], Dict[str, object]] = {}
    per_crate: Dict[str, Counter] = defaultdict(Counter)
    sample_loops: Dict[str, List[Dict[str, object]]] = defaultdict(list)

    for crate, ll_path in ll_files:
        try:
            ir_text = ll_path.read_text(errors="ignore")
        except OSError:
            continue
        tables, loops = detect_all_math_loops_from_llvm_ir(ir_text)
        for t in tables:
            key = (t.bits, t.reflected, t.poly)
            label = f"crc{t.bits}_{'ref' if t.reflected else 'norm'}_{hex(t.poly)}"
            table_poly_counts[label] += 1
            per_crate[crate][f"table:{label}"] += 1
            if key not in poly_details:
                poly_details[key] = {
                    "bits": t.bits,
                    "reflected": t.reflected,
                    "poly_hex": hex(t.poly),
                    "max_slice_by": t.slice_by,
                    "crates": set(),
                    "occurrences": 0,
                }
            poly_details[key]["max_slice_by"] = max(poly_details[key]["max_slice_by"], t.slice_by)
            poly_details[key]["crates"].add(crate)
            poly_details[key]["occurrences"] += 1

        for lp in loops:
            family_counts[lp.family] += 1
            per_crate[crate][lp.family] += 1
            if len(sample_loops[lp.family]) < 8:
                sample_loops[lp.family].append(
                    {
                        "crate": crate,
                        "file": ll_path.name,
                        "location": lp.location[:120],
                        "unroll_detected": lp.unroll_detected,
                        "metadata": lp.metadata,
                    }
                )

    extracted_polys = []
    for _k, info in sorted(poly_details.items()):
        extracted_polys.append(
            {
                "bits": info["bits"],
                "reflected": info["reflected"],
                "poly_hex": info["poly_hex"],
                "max_slice_by": info["max_slice_by"],
                "crates": sorted(info["crates"]),
                "occurrences": info["occurrences"],
            }
        )

    return CensusReport(
        total_ll_files=len(ll_files),
        total_crates_scanned=len(crates_seen),
        family_counts=dict(sorted(family_counts.items())),
        table_counts_by_poly=dict(sorted(table_poly_counts.items())),
        extracted_polynomials=extracted_polys,
        per_crate_hits={k: dict(sorted(v.items())) for k, v in sorted(per_crate.items()) if v},
        sample_loops={k: v for k, v in sorted(sample_loops.items())},
    )


if __name__ == "__main__":
    rep = run_train50_census()
    print(json.dumps(rep.__dict__, indent=2))

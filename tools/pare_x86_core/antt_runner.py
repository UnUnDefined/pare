"""Shared isolated AnTT + antt-core runner for Pare's x86-model engine.

Strictly enforces:
- `antt check -j 1` (or `-j 2` max for CPU courtesy) with 0 rejected and 0 holes
- `antt-core --allow-native-ext nat --hashes -j 1` with `axioms: none`
- Isolated cache directory symlinking read-only prebuilt `X86`, `std`, and `native`
  `.oantt` artifacts so concurrent worktrees never collide and `antt-core` checks
  only the active package plus its exact dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Dict, Mapping, Optional, Sequence, Tuple

RATTLE_ROOT = Path("/home/micah/rattle-lab/rattle")
X86_MODEL_ROOT = Path(os.getenv("PARE_X86_MODEL", RATTLE_ROOT / "x86-model"))
X86_MODEL_ANTT = X86_MODEL_ROOT / "x86" / "antt"
ANTT_HOME = Path(os.getenv("ANTT_HOME", RATTLE_ROOT / "antt"))
STD_LIB = ANTT_HOME / "lib"
NATIVE_LIB = ANTT_HOME / "lib" / "native"
GLOBAL_ANTT_CACHE = Path(os.getenv("PARE_GLOBAL_ANTT_CACHE", Path.home() / ".cache" / "antt"))

ANTT_BIN = Path("/home/micah/bin/antt")
if not ANTT_BIN.is_file():
    ANTT_BIN = ANTT_HOME / "target" / "release" / "antt"
ANTT_CORE_BIN = ANTT_HOME / "target" / "release" / "antt-core"

BASE_CACHE_PREFIXES = ("X86.", "X86.oantt", "native.", "native.oantt", "std.", "std.oantt")
CACHE_NOTE = "; {} from the cache ON TRUST, neither elaborated nor checked again (--no-cache checks everything)"


def parse_antt_verdicts(antt_out: str, package: str) -> Dict[str, Tuple[int, int, int]]:
    """Parse strict per-module `(admitted, rejected, holes)` verdicts from `antt check`.

    Soundness rules (P5):
    - If `AxiomNotAccepted` appears anywhere in the output, NOTHING is accepted (`{}`).
    - Every closing verdict line is matched to end-of-line (`$`). Any trailing note
      mentioning `axiom`, `AxiomNotAccepted`, `stopped before the end of the file`,
      `undetermined`, or `hole` — or any unrecognized trailing text beyond the exact
      cache note — counts as a rejection even when `verify_core=False`.
    """
    if "AxiomNotAccepted" in antt_out:
        return {}
    verdicts: Dict[str, Tuple[int, int, int]] = {}
    line_re = (
        r"^"
        + re.escape(package)
        + r"/(\w+)\.antt: (\d+) declaration\(s\) admitted(.*)$"
    )
    for m in re.finditer(line_re, antt_out, re.M):
        mod_name = m.group(1)
        admitted = int(m.group(2))
        tail = m.group(3)
        counts = re.match(r"(?:, (\d+) rejected)?(?:, (\d+) with holes)?", tail)
        rejected = int(counts.group(1) or 0) if counts else 0
        holes = int(counts.group(2) or 0) if counts else 0
        note = tail[counts.end() :] if counts else tail
        if re.search(
            r"axiom|AxiomNotAccepted|stopped before the end of the file|undetermined|hole",
            note,
            re.IGNORECASE,
        ):
            rejected += 1
        elif note:
            cached = re.fullmatch(r"; (\d+) from the cache ON TRUST.*", note)
            unchanged = note.startswith(" (unchanged ") and note.endswith(")")
            if not unchanged and not (cached and note == CACHE_NOTE.format(cached.group(1))):
                rejected += 1
        verdicts[mod_name] = (admitted, rejected, holes)
    return verdicts


@dataclass(frozen=True)
class AnTTCheckResult:
    package: str
    passed: bool
    axioms: str
    admitted: int
    rejected: int
    holes: int
    verdicts: Dict[str, Tuple[int, int, int]]
    statement_hashes: Dict[str, str]
    elapsed_check_s: float
    elapsed_core_s: float
    antt_output: str
    core_output: str
    errors: Dict[str, str] = field(default_factory=dict)


def available() -> bool:
    return (
        ANTT_BIN.is_file()
        and ANTT_CORE_BIN.is_file()
        and (X86_MODEL_ANTT / "X86").is_dir()
        and STD_LIB.is_dir()
        and NATIVE_LIB.is_dir()
    )


def populate_isolated_cache(cache_dir: Path) -> None:
    """Symlink read-only X86/std/native .oantt artifacts into an isolated cache dir."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    if not GLOBAL_ANTT_CACHE.is_dir():
        return
    for entry in GLOBAL_ANTT_CACHE.iterdir():
        name = entry.name
        if not name.endswith(".oantt"):
            continue
        if any(name == p or name.startswith(p) for p in BASE_CACHE_PREFIXES):
            dst = cache_dir / name
            if not dst.exists() and not dst.is_symlink():
                os.symlink(entry, dst)


def clean_package_artifacts(cache_dir: Path, package: str) -> None:
    if not cache_dir.is_dir():
        return
    for p in cache_dir.glob(f"{package}.*.oantt"):
        p.unlink(missing_ok=True)
    root_oantt = cache_dir / f"{package}.oantt"
    root_oantt.unlink(missing_ok=True)


def run_antt_project(
    package: str,
    modules: Mapping[str, str],
    *,
    show_symbols: Sequence[str] = (),
    verify_core: bool = True,
    jobs: int = 1,
    timeout: int = 600,
    workdir: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
) -> AnTTCheckResult:
    """Write an AnTT project, check with `antt check`, and verify with `antt-core`."""
    jobs = max(1, min(int(jobs), 2))
    temp_ctx = tempfile.TemporaryDirectory(prefix=f"pare_{package}_") if workdir is None else None
    try:
        root = (Path(temp_ctx.name) if temp_ctx is not None else Path(workdir)).resolve()
        root.mkdir(parents=True, exist_ok=True)
        cache = (Path(cache_dir) if cache_dir is not None else (root / "_cache")).resolve()
        populate_isolated_cache(cache)
        clean_package_artifacts(cache, package)

        pkg_dir = root / package
        if pkg_dir.exists():
            shutil.rmtree(pkg_dir)
        pkg_dir.mkdir(parents=True)

        project_json = {
            "name": package,
            "src": package,
            "mounts": {
                "X86": str(X86_MODEL_ANTT),
                "std": str(STD_LIB),
                "native": str(NATIVE_LIB),
            },
            "native-extensions": ["nat"],
        }
        (root / "antt-project.json").write_text(
            json.dumps(project_json, indent=2) + "\n", encoding="utf8"
        )

        lib_lines = []
        for mod_name, src_text in modules.items():
            (pkg_dir / f"{mod_name}.antt").write_text(src_text, encoding="utf8")
            lib_lines.append(f"pub mod {mod_name}")
        (pkg_dir / "Lib.antt").write_text("\n".join(lib_lines) + "\n", encoding="utf8")

        env = dict(
            os.environ,
            TERM="dumb",
            ANTT_HOME=str(ANTT_HOME),
            ANTT_CACHE_DIR=str(cache),
        )

        t0 = time.perf_counter()
        check_log = root / "_antt_check.log"
        with check_log.open("w", encoding="utf8") as f_chk:
            r1 = subprocess.run(
                [str(ANTT_BIN), "check", "-j", str(jobs), package],
                cwd=root,
                env=env,
                stdout=f_chk,
                stderr=subprocess.STDOUT,
                timeout=timeout,
            )
        dt_check = time.perf_counter() - t0
        antt_out = check_log.read_text(encoding="utf8", errors="replace")

        verdicts = parse_antt_verdicts(antt_out, package)

        errors: Dict[str, str] = {}
        for mod_name in modules:
            adm, rej, holes = verdicts.get(mod_name, (0, 1, 0))
            if rej > 0 or holes > 0 or mod_name not in verdicts:
                found = re.search(
                    r"^"
                    + re.escape(package)
                    + "/"
                    + re.escape(mod_name)
                    + r"\.antt:\d+:\d+: (?!note|warning)(\w+): (.{0,400})",
                    antt_out,
                    re.M | re.S,
                )
                errors[mod_name] = (
                    (found.group(1) + ": " + " ".join(found.group(2).split())[:300])
                    if found
                    else ("AxiomNotAccepted" if "AxiomNotAccepted" in antt_out else "rejected")
                )

        total_adm = sum(v[0] for k, v in verdicts.items() if k != "Lib")
        total_rej = sum(v[1] for k, v in verdicts.items() if k != "Lib")
        total_holes = sum(v[2] for k, v in verdicts.items() if k != "Lib")
        check_ok = (
            r1.returncode == 0
            and "AxiomNotAccepted" not in antt_out
            and total_rej == 0
            and total_holes == 0
            and all(m in verdicts for m in modules)
        )

        core_out = ""
        dt_core = 0.0
        axioms_str = "unchecked"
        hashes: Dict[str, str] = {}
        core_ok = True

        if verify_core and check_ok:
            t1 = time.perf_counter()
            core_cmd = [
                str(ANTT_CORE_BIN),
                "--allow-native-ext",
                "nat",
                "--hashes",
                "-j",
                str(jobs),
            ]
            for sym in show_symbols:
                full_sym = sym if sym.startswith(f"{package}.") else f"{package}.{sym}"
                core_cmd.extend(["--show", full_sym])
            core_cmd.append(str(cache))

            # P6 soundness/liveness: write `antt-core --show ... --hashes` output
            # to a temporary file rather than a pipe to prevent `anon_pipe_write`
            # deadlocks on multi-MB certificate hash dumps.
            core_log = root / "_antt_core.log"
            with core_log.open("w", encoding="utf8") as f_core:
                r2 = subprocess.run(
                    core_cmd,
                    cwd=root,
                    env=env,
                    stdout=f_core,
                    stderr=subprocess.STDOUT,
                    timeout=timeout,
                )
            dt_core = time.perf_counter() - t1
            core_out = core_log.read_text(encoding="utf8", errors="replace")

            for m in re.finditer(
                r'content hash of the statement of "([^"]+)":\s*([0-9a-f]{64})',
                core_out,
            ):
                hashes[m.group(1)] = m.group(2)

            axioms_lines = re.findall(r"axioms:\s*([^\n;]+)", core_out)
            if r2.returncode == 0 and "passed" in core_out:
                if show_symbols:
                    axioms_ok = bool(axioms_lines) and all(a.strip() == "none" for a in axioms_lines)
                else:
                    axioms_ok = "axioms:" not in core_out or all(
                        a.strip() == "none" for a in axioms_lines
                    )
                axioms_str = "none" if axioms_ok else ";".join(axioms_lines)
                core_ok = axioms_ok and len(hashes) >= len(show_symbols)
            else:
                axioms_str = "failed"
                core_ok = False
        elif not check_ok:
            core_ok = False
            axioms_str = "check_failed"
            # Never leave partial `.oantt` files from a rejected run inside a shared cache dir.
            clean_package_artifacts(cache, package)

        return AnTTCheckResult(
            package=package,
            passed=check_ok and core_ok,
            axioms=axioms_str,
            admitted=total_adm,
            rejected=total_rej,
            holes=total_holes,
            verdicts=verdicts,
            statement_hashes=hashes,
            elapsed_check_s=round(dt_check, 3),
            elapsed_core_s=round(dt_core, 3),
            antt_output=antt_out,
            core_output=core_out,
            errors=errors,
        )
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()

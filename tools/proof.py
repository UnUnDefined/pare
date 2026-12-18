"""Instantiate an AnTT project using pinned upstream sources and actual ELF bytes."""

import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REV = "3237c1496bb7566637d2bacf51c67d8c984d4e56"


def create(project: Path, upstream: Path, code: bytes | None):
    """Prepare a fresh project. This assumes a trusted local checkout and checker."""
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=upstream, text=True).strip()

    if git("rev-parse", "HEAD") != REV:
        raise ValueError(f"Expected Rattle {REV}")
    if git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("Use a clean upstream checkout")

    example = upstream / "rattle/tests/programs/assembly"
    spec = project / "src/assembly/specs"
    spec.mkdir(parents=True)
    modules = "pub mod Export" if code is None else "pub mod Proof\npub mod Bridge"
    (project / "src/Lib.antt").write_text(f"pub mod assembly\n{modules}\n")
    (project / "src/assembly/Lib.antt").write_text("pub mod specs\n")
    shutil.copyfile(example / "specs/Lib.antt", spec / "Lib.antt")
    shutil.copyfile(example / "specs/AddScaled.antt", spec / "AddScaled.antt")
    mounts = {
        "RattleAssembly": "rattle/logic/assembly",
        "native": "antt/lib/native",
        "std": "antt/lib",
    }
    config = {
        "name": "Rattle",
        "mounts": {name: str(upstream / path) for name, path in mounts.items()},
        "native-extensions": ["nat", "char", "string"],
    }
    (project / "antt-project.json").write_text(json.dumps(config, indent=2))
    if code is None:
        shutil.copyfile(ROOT / "proof/Export.antt", project / "src/Export.antt")
        return
    shutil.copyfile(example / "proofs/AddScaled.antt", project / "src/Proof.antt")
    template = (ROOT / "proof/Bridge.antt").read_text(encoding="utf8")
    if template.count("[ LINKED_BYTES ]") != 1:
        raise ValueError("Expected exactly one byte literal slot in the proof template")
    statement = template.replace("[ LINKED_BYTES ]", "[ " + ", ".join(map(str, code)) + " ]")
    (project / "src/Bridge.antt").write_text(statement, encoding="utf8")

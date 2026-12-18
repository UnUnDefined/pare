"""Read saved vectorizer diagnostics without running the target project.

One way to collect these for a trusted library on stable Rust is

    cargo rustc --release --lib -- -C target-cpu=native -C debuginfo=1 \\
        -C codegen-units=1 -C remark=loop-vectorize 2>remarks.log

Some iterators are attributed to the standard library. Preserve the location
as reported and never infer a missed optimization from an absent diagnostic.
"""

import json
from pathlib import Path
import re


_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_LOCATION = r"(?P<file>.+?):(?P<line>[0-9]{1,10}):(?P<column>[0-9]{1,10})"
_RUSTC = re.compile(
    rf"note: {_LOCATION} loop-vectorize \((?P<kind>success|missed|analysis)\): (?P<message>.+)"
)
# LLVM's -pass-remarks* output carries no pass name or diagnostic kind.
# Accept only unambiguous vectorizer messages, even in a mixed build log.
_LLVM = re.compile(
    rf"remark: {_LOCATION}: (?P<message>(?:vectorized loop|loop not vectorized)\b.*)"
)


def _diagnostic(line: str) -> str:
    """Extract the rustc diagnostic from a direct or Cargo-wrapped JSON line."""
    if not line.startswith("{"):
        return line
    try:
        data = json.loads(line)
    except (json.JSONDecodeError, RecursionError):
        return ""
    if not isinstance(data, dict):
        return ""
    if data.get("reason") == "compiler-message":
        data = data.get("message")
    if not isinstance(data, dict) or data.get("level") != "note":
        return ""
    message = data.get("message")
    return "note: " + message if isinstance(message, str) else ""


def parse_remarks(path: Path) -> list[dict]:
    """Parse rustc notes, Cargo/rustc JSON lines or raw LLVM remarks in order.

    Locations use the original filename and 1-based line and column numbers.
    Column zero means unknown. A loop may have several messages or disagreeing
    outcomes across inlined or monomorphized instances. Keep all of them.
    """
    records = []
    with path.open(encoding="utf-8", errors="replace") as stream:
        for raw in stream:
            text = _ANSI.sub("", _diagnostic(raw.strip())).split("\n", 1)[0]
            note = _RUSTC.fullmatch(text)
            match = note or _LLVM.fullmatch(text)
            if not match or int(match["line"]) == 0:
                continue
            message = match["message"]
            kind = note["kind"] if note else None
            # Success can mean interleaving without vectorization.
            if kind in (None, "success") and message.startswith("vectorized loop"):
                status = "vectorized"
            elif kind == "missed" or (not note and message == "loop not vectorized"):
                status = "missed"
            else:
                status = "analysis"
            records.append(
                {
                    "file": match["file"],
                    "line": int(match["line"]),
                    "column": int(match["column"]),
                    "status": status,
                    "message": message,
                }
            )
    return records

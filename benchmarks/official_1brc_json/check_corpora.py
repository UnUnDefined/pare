"""Optional independent validation of a DUMP_CORPORA=1 run, outside timing."""
import csv
from hashlib import sha256
import json
from pathlib import Path

BUILD = Path(__file__).resolve().parent / ".build"
MIB = 1 << 20
if not __debug__:
    raise SystemExit("Run without -O so assertions are enabled")


def weather():
    stats = {}
    with (BUILD / "measurements.txt").open("rb") as rows:
        for i, row in enumerate(rows, 1):
            name, raw = row.split(b";")
            assert raw[-3] == ord(".") and raw.endswith(b"\n")
            value = int(raw.replace(b".", b""))
            assert -999 <= value <= 999
            if name not in stats:
                stats[name] = [value, value, 0, 0]
            s = stats[name]
            if value < s[0]:
                s[0] = value
            if value > s[1]:
                s[1] = value
            s[2] += value
            s[3] += 1
    assert i == 10_000_000 and len(stats) == 152
    assert min(s[0] for s in stats.values()) == -999
    assert max(s[1] for s in stats.values()) == 999
    entries = []
    for name, (low, high, total, count) in sorted(stats.items()):
        q, remainder = divmod(total, count)
        mean = q + (2 * remainder >= count)
        triple = "/".join(f"{v/10:.1f}" for v in (low, mean, high))
        entries.append(f"{name.decode('ascii')}={triple}")
    result = "{" + ", ".join(entries) + "}"
    assert result.encode("ascii") == (BUILD / "aggregate.txt").read_bytes()
    print(f"1BRC passed for {i:,} rows and {len(stats)} exact station outputs")


def structural():
    tweets = BUILD / "tweets.ndjson"
    logs = BUILD / "logs.csv"
    assert tweets.stat().st_size == logs.stat().st_size == 32 * MIB
    lengths = set()
    payloads = 0
    with tweets.open("rb") as lines:
        for i, line in enumerate(lines, 1):
            assert line.endswith(b"\n")
            obj = json.loads(line)
            if "attachment" in obj:
                assert len(obj["attachment"]["data"]) == 4 * MIB
                payloads += 1
            else:
                lengths.add(len(obj["text"].encode()))
    assert payloads == 1 and min(lengths) == 40 and max(lengths) == 180
    print(f"NDJSON passed for {i:,} records, 40–180 byte posts and one 4 MiB payload")
    with logs.open(encoding="ascii", newline="") as lines:
        for i, fields in enumerate(csv.reader(lines, strict=True), 1):
            assert len(fields) == 8 and int(fields[1]) == i-1
            assert "," in fields[-1] and "\n" not in fields[-1]
    assert i == 337_210
    print(f"CSV passed for {i:,} rows with eight fields each")


if __name__ == "__main__":
    weather()
    structural()
    for name in ("measurements.txt", "aggregate.txt", "tweets.ndjson", "logs.csv"):
        with (BUILD / name).open("rb") as f:
            digest = sha256()
            while block := f.read(MIB):
                digest.update(block)
        print(digest.hexdigest(), name)

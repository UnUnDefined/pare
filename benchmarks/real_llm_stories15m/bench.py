"""Serial, counterbalanced end-to-end trials. Always run with Python assertions."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import struct
import subprocess

from reference import D, run_reference, contract_check

CPU = int(os.getenv("BENCH_CPU", "0"))
ROUNDS = int(os.getenv("ROUNDS", "5"))
REGIMES = ["fp32", "q8g32", "q8g64", "q8", "q7", "q16", "q8pad", "q7pad"]
C = ["run", "runq", "run-cli", "runq-cli"]
PROMPT_IDS = [1, 9038, 2501, 263, 931, 29892]
STAGES = ["layers", "classifier", "scores", "values", "softmax", "norm",
          "quant", "swiglu", "rope", "argmax", "other"]


def variants(regime):
    names = ["native", "pare"]
    if regime.startswith("q7"):
        names.extend(["native-hoist", "pare-hoist"])
    return [f"{regime}/{name}" for name in names]


def rust(name, *args):
    regime, engine = name.split("/")
    output = subprocess.check_output(["taskset", "-c", str(CPU), D / engine, regime, *args], cwd=D)
    elapsed, profile, ids, text = output.split(b"\n", 3)
    times = json.loads(profile)
    assert len(times) == len(STAGES)
    return dict(tokens=256, elapsed_ns=int(elapsed), ids=json.loads(ids),
                text=text.decode(), profile=dict(zip(STAGES, times)))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def remember(results, name, row):
    ids = row["ids"]
    if ids is not None:
        assert ids[:6] == PROMPT_IDS and len(ids) == 262 and row["tokens"] == 256
        assert all(0 <= i < 32000 for i in ids)
    info = results.setdefault(name, dict(ids=ids, text=row["text"], tokens=row["tokens"], ns=[]))
    assert (info["ids"], info["text"], info["tokens"]) == (ids, row["text"], row["tokens"]), name
    if ids is not None:
        info["ids_sha256"] = digest(struct.pack("<256I", *ids[6:]))
    return info


def validate(results):
    # Independent full-vocabulary comparison, separate from all reported times.
    for mode in REGIMES:
        base = mode.removesuffix("pad") + "/native"
        for name in variants(mode):
            path = D / (name.replace("/", "-") + ".logits")
            row = rust(name, "trace", path)
            info = remember(results, name, row)
            assert path.stat().st_size == 256*32000*4
            data = path.read_bytes()
            info["logits_sha256"] = digest(data)
            assert row["ids"] == results[base]["ids"] and row["text"] == results[base]["text"], name
            if name != base:
                assert data == (D / (base.replace("/", "-") + ".logits")).read_bytes(), name
            print("validated", name, info["ids_sha256"][:12], info["logits_sha256"][:12])
    for name in C:
        row = run_reference(name, CPU)
        remember(results, name, row)
        print("validated", name, row["tokens"])


def cpu_stats():
    prefix = f"cpu{CPU} "
    line = next(s for s in Path("/proc/stat").read_text().splitlines() if s.startswith(prefix))
    return list(map(int, line.split()[1:9]))


def check_math(data):
    # The default C timings stand. Change the FP policy only for validation.
    data["contract"] = {}
    for name, native in [("run", "fp32/native"), ("runq", "q8g32/native")]:
        a = contract_check(name, CPU)
        b = data["results"][native]
        matches = dict(logits=a["logits_equal"], ids=a["ids"] == b["ids"], text=a["text"] == b["text"])
        data["contract"][name] = matches
        print("C explicit FMA", name, matches)


def main():
    if not __debug__ or ROUNDS < 1 or os.sched_getaffinity(0) != {CPU}:
        raise RuntimeError("use taskset, positive ROUNDS and enabled assertions")
    meta = json.loads((D / "build.json").read_text())
    assert int(meta["cpu"]) == CPU
    data = dict(cpu=CPU, build=meta, start=datetime.now().astimezone().isoformat(),
                cpu_model=Path("/proc/cpuinfo").read_text().split("model name", 1)[1].splitlines()[0].split(":")[-1].strip(),
                l3=Path(f"/sys/devices/system/cpu/cpu{CPU}/cache/index3/size").read_text().strip(),
                results={}, trials=[], rounds=ROUNDS)
    results = data["results"]
    validate(results)
    rng = random.Random(15000000)
    groups = [variants(m) for m in REGIMES] + [["run", "runq"], ["run-cli", "runq-cli"]]
    data["load_start"] = os.getloadavg()
    for n in range(ROUNDS):
        rng.shuffle(groups)
        for pair in groups:
            for name in (pair if n % 2 == 0 else reversed(pair)):
                start = cpu_stats()
                row = run_reference(name, CPU) if name in C else rust(name)
                delta = [b-a for a, b in zip(start, cpu_stats())]
                if name not in C:
                    assert not any(row["profile"].values())
                info = remember(results, name, row)
                ns = row["elapsed_ns"]
                info["ns"].append(ns)
                data["trials"].append(dict(round=n+1, name=name, elapsed_ns=ns, cpu_jiffies=delta))
                print(f"{n+1}/{ROUNDS} {name:22} {row['tokens']*1e9/ns:9.3f} tok/s")
        (D / "partial.json").write_text(json.dumps(data, indent=2) + "\n")
    data["load_end"] = os.getloadavg()
    for mode in REGIMES:
        for name in variants(mode):
            row = rust(name, "profile")
            info = remember(results, name, row)
            assert 0.99 <= sum(row["profile"].values()) / row["elapsed_ns"] <= 1.001
            info.update(profile=row["profile"], profile_ns=row["elapsed_ns"])
            print("profiled", name)
    check_math(data)
    data["end"] = datetime.now().astimezone().isoformat()
    (D / "results.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()

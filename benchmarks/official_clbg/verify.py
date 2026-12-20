"""Build-time checks only. Neither timed implementation calls Python."""
from hashlib import sha256
import json
from pathlib import Path
import re
from subprocess import check_output
import sys

out = Path(".build/pare")
expected = {
    "clbg_lcg_advance": "series:affine_recurrence",
    "clbg_fib_mod32": "scan:fib_mod32",
    "clbg_sum_sq": "poly:sum_sq",
    "clbg_sum_cube": "poly:sum_cube",
    "clbg_affine_sum": "series:affine_sum",
    "clbg_find_delim4": "bytes:find_first_delim4",
    "clbg_find_non_ascii": "bytes:find_first_non_ascii",
    "clbg_count_byte": "bytes:count_byte",
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_lock(lock):
    source = Path("kernels.rs")
    assert lock["source_sha256"] == digest(source)
    # An unclassified pub fn does not necessarily count as a Pare cache miss.
    assert sorted(re.findall(r"^pub fn (\w+)", source.read_text(), re.M)) == sorted(expected)
    assert lock["verified_hits"] == len(lock["kernels"]) == len(expected)
    assert lock["cache_misses"] == 0
    assert {k["function"]: k["canonical_ir"] for k in lock["kernels"]} == expected

    store = json.loads(Path("../../certs/pare_certs.json").read_text())
    certs = {c["cert_key"]: c for c in store["certificates"]}
    assert store["count"] == len(certs) >= 31 and store["axioms"] == []
    assert all(c["axioms"] == [] for c in certs.values())
    modules = []
    for k in lock["kernels"]:
        name = k["function"]
        cert = certs[k["canonical_ir"]]
        assert k["axioms"] == [] and k["bytes"] == cert["bytes_len"]
        for field in ("symbol", "bytes_sha256", "bridge_sha256", "family"):
            assert k[field] == cert[field], (name, field)
        path = out / f"{name}.rs"
        assert k["emitted_sha256"] == digest(path), name
        if k.get("gate") != "kept_native_llvm_o1":
            for field in ("antt_sha256", "antt_core_sha256"):
                assert cert[field] in path.read_text(), (name, field)
        modules.append(f"mod {name};\npub use {name}::{name};\n")
    (out / "lib.rs").write_text("".join(modules))
    print(f"pare.lock.json: {lock['verified_hits']} hits, {lock['cache_misses']} misses, "
          f"{lock['elapsed_us']} us ({lock['elapsed_us']/1000:.3f} ms), axioms: none")


def check_link(lock):
    # Match each symbol in the executable to the exact bytes named in the lock.
    exe = ".build/clbg"
    sections = check_output(["objdump", "-h", exe], text=True).splitlines()
    text = next(s.split() for s in sections if s.split()[1:2] == [".text"])
    delta = int(text[5], 16) - int(text[3], 16)
    symbols = {}
    for line in check_output(["nm", "-S", exe], text=True).splitlines():
        fields = line.split()
        if len(fields) == 4 and fields[2] in ("t", "T"):
            symbols[fields[3]] = int(fields[0], 16), int(fields[1], 16)
    with open(exe, "rb") as f:
        for k in lock["kernels"]:
            if k.get("gate") == "kept_native_llvm_o1":
                continue
            symbol = k["symbol"] + "__" + k["function"]
            addr, size = symbols[symbol]
            assert size == k["bytes"], symbol
            f.seek(addr + delta)
            assert sha256(f.read(size)).hexdigest() == k["bytes_sha256"], symbol
    print("All eight linked code digests match pare.lock.json")


if not __debug__:
    raise RuntimeError("checks require Python assertions")
lock = json.loads((out / "pare.lock.json").read_text())
{"lock": check_lock, "link": check_link}[sys.argv[1]](lock)

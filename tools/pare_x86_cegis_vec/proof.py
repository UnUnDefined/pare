"""Certificates for the live SysV leaf ABI. Every call processes exactly 32 bytes."""

from contextlib import contextmanager
from dataclasses import replace
from functools import cache as once, lru_cache
from importlib.metadata import version
import json
from pathlib import Path
import pickle
import re
import resource
import shutil
import subprocess
import sys
import tempfile

import z3 as z

from pare_x86_core import cache, elf
from pare_x86_core.solver import TOOLS, checked, digest, dual, require

from . import antt_cert, cegis_synth, smt_verify
from .spec import BytePredicate, ByteTransform, LoopSpec

FEATURES = ("avx2", "bmi1", "popcnt", "gfni")
PREFIX = "__pare_cv_"


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def store():
    return cache.cache_root("cegis_vec")


@once
def verifier():
    model = [antt_cert.ANTT_BIN, antt_cert.ANTT_CORE_BIN, *sorted(antt_cert.X86_MODEL_ANTT.rglob("*.antt"))]
    return cache.verifier_digest(
        __file__, ("antt_cert.py", "cegis_synth.py", "smt_verify.py", "proof.py", "spec.py"),
        *[version(p) for p in ("bitwuzla", "z3-solver", "iced-x86")], *[digest(p.read_bytes()) for p in model])


def describe(spec):
    return dict(
        kind=spec.kind,
        param=spec.param_kind,
        predicate=spec.predicate.bits256 if spec.predicate else None,
        transform=spec.transform.to_bytes().hex() if spec.transform else None,
    )


@lru_cache(256)
def build(description, features):
    d = json.loads(description)
    spec = LoopSpec(
        d["kind"],
        param_kind=d["param"],
        predicate=BytePredicate(d["predicate"]) if d["predicate"] is not None else None,
        transform=ByteTransform(tuple(bytes.fromhex(d["transform"]))) if d["transform"] else None,
    )
    k = cegis_synth.synthesize_kernel(spec, allowed_features=features, use_uica=False)
    if not set(k.required_features) <= set(features) <= set(FEATURES):
        raise ValueError("invalid CEGIS features")
    mask = sum(1 << FEATURES.index(f) for f in k.required_features)
    symbol = PREFIX + str(format(mask, "x")) + "_" + digest(description + k.code_bytes)
    return replace(k, symbol=symbol)


def kernel(spec, enabled):
    return build(encode(describe(spec)), tuple(f for f in FEATURES if f in enabled))


def _deserialize_kernel_for_worker(payload):
    return pickle.loads(payload)          # written by `machine` in the parent process


def _machine_in_process(k):
    """Digest of the bytes, once they are proved for the 32 bytes every call processes.

    The LLVM guard admits disjoint and identical buffers only.
    """
    cases = [("disjoint_n32", 32, smt_verify.DST, smt_verify.SRC)]
    if k.spec.kind in ("scan_and_copy", "lane_map"):
        cases.append(("inplace_n32", 32, smt_verify.SRC, smt_verify.SRC))
    result = smt_verify.verify_cases(k, cases)
    if not (result.verified and result.bitwuzla_status == result.z3_status == "unsat"):
        raise ValueError(f"CEGIS machine proof failed: {result}")
    return digest(k.code_bytes)


def _machine_worker_main():
    # Pipe core_pattern (e.g. |/wsl-capture-crash) ignores RLIMIT_CORE=0;
    # clear PR_SET_DUMPABLE too so a crashed worker never stalls.
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        import ctypes
        ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)
    except Exception:
        pass
    print(_machine_in_process(_deserialize_kernel_for_worker(sys.stdin.buffer.read())))


def _machine_worker_cmd():
    return [sys.executable, "-B", "-c",
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "from pare_x86_cegis_vec.proof import _machine_worker_main; _machine_worker_main()", TOOLS]


def machine(k):
    """Prove the kernel in a child, with one fresh attempt if a signal kills it."""
    payload = pickle.dumps(k)
    out, retried = checked(lambda: subprocess.run(_machine_worker_cmd(), input=payload, capture_output=True),
                           "CEGIS machine verifier")
    if out.strip() != digest(k.code_bytes).encode():
        raise ValueError("CEGIS machine verifier returned unexpected digest")
    return retried


def prove(bad, name, *, fixed=False):
    """Only exact successful SMT queries are cached, never shape matches."""
    solver = z.Solver()
    solver.add(bad)
    query = "(set-logic QF_BV)\n" + solver.sexpr()
    result = dict(bitwuzla="unsat", z3="unsat", smt2_sha256=digest(query.encode()))
    evidence = encode(dict(result, verifier_sha256=verifier()))
    root = store() / "ir"
    root.mkdir(exist_ok=True)
    path = root / (digest(evidence) + ".json")
    with cache.locked(path):
        if path.exists():
            if path.read_bytes() != evidence:
                raise ValueError("invalid CEGIS IR proof cache")
        else:
            require(dual(query, fixed) == result, name)
            cache.publish(path, evidence)
    return dict(property=name, **result)


@contextmanager
def private_model(root):
    """AnTT deletes old project modules, so every replay gets its own copy of the model."""
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        for prefix in ("X86.", "native.", "std."):
            for p in antt_cert.GLOBAL_READONLY_CACHE.glob(prefix + "*.oantt"):
                shutil.copyfile(p, Path(tmp) / p.name)
        yield Path(tmp)


def replay(k, root):
    with private_model(root) as model:
        cert = antt_cert.certify_kernel_antt(k, cache_dir=model)
    if not cert.passed or cert.axioms != "none" or cert.kernel_code_sha256 != k.code_sha256:
        raise ValueError("CEGIS AnTT replay failed")
    return dict(
        axioms=cert.axioms,
        module=cert.module_name,
        statements=cert.statement_hashes,
        encodings=cert.certified_instructions,
        negative=list(cert.negative_feature_proofs),
    )


def read(path):
    record = json.loads(path.read_bytes())
    if digest(encode(record["proof"])) != record["sha256"]:
        raise ValueError("corrupt CEGIS proof cache")
    return record["proof"]


def certify(k):
    root = store()
    expected = dict(
        symbol=k.symbol,
        sha256=digest(k.code_bytes),
        size=len(k.code_bytes),
        spec=describe(k.spec),
        features=list(k.required_features),
        abi=k.abi_sig,
        verifier_sha256=verifier(),
        machine=dict(bitwuzla="unsat", z3="unsat", length=32),
    )
    if expected["sha256"] != k.code_sha256:
        raise ValueError("CEGIS byte digest mismatch")
    path = root / (k.symbol + ".json")
    with cache.locked(path):
        hit = path.is_file()
        if hit:
            info = read(path)
            hit = info["verifier_sha256"] == verifier()
        if not hit:
            machine(k)
            info = dict(expected, antt=replay(k, root))
        cert = info["antt"]
        raw = {k.code_bytes[i.ip : i.next_ip].hex() for i in k.decode_instructions()}
        if (
            info != dict(expected, antt=cert)
            or cert["axioms"] != "none"
            or not cert["statements"]
            or not cert["encodings"]
            or not set(cert["encodings"].values()) <= raw
            or not all(re.fullmatch("[0-9a-f]{64}", h) for h in cert["statements"].values())
        ):
            raise ValueError("CEGIS certificate mismatch")
        if not hit:
            cache.publish(path, encode(dict(proof=info, sha256=digest(encode(info)))))
    return dict(info, cache_hit=hit, certificate_sha256=digest(encode(info)))


def linked(binary):
    """Re-synthesize each kernel from its description and compare the bytes in the ELF."""
    def resolve(symbol, _):
        if not re.fullmatch(PREFIX + r"[0-9a-f]_[0-9a-f]{64}", symbol):
            raise ValueError("invalid CEGIS symbol")
        info = read(store() / (symbol + ".json"))
        k = build(encode(info["spec"]), tuple(info["features"]))
        return k, lambda: certify(k)

    for row in elf.audit(binary, PREFIX, "CEGIS", resolve):
        yield dict(row, symbol=row["symbol"][2:])


@lru_cache(8)
def inline_certificate(root):
    """Pin all model statements, including both negative CPUID controls."""
    source, names = antt_cert.inline_statements()
    seal = "39e330a7bd98a267bd90302408a9c7de19e660ece58f477a2fe3787ea2b4d5a9"
    key = digest(source.encode() + verifier().encode())
    path = root / ("inline-" + key + ".json")
    with cache.locked(path):
        if path.exists():
            hashes = json.loads(path.read_bytes())
        else:
            with private_model(root) as model:
                passed, axioms, _, hashes, *_ = antt_cert._run_antt_check(
                    "ShortString", source, names, model
                )
            if not passed or axioms != "none":
                raise ValueError("inline AnTT verification failed")
        if digest(encode(hashes)) != seal:
            raise ValueError("inline AnTT statement mismatch")
        if not path.exists():
            cache.publish(path, encode(hashes))
    return dict(axioms="none", module="CegisCert.ShortString", statements_sha256=seal)

"""Certificates for the live SysV leaf ABI. Every call processes exactly 32 bytes."""

from dataclasses import replace
import fcntl
from functools import cache, lru_cache
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import resource
import shutil
import subprocess
import sys
import tempfile

from . import antt_cert, cegis_synth, smt_verify
from .spec import BytePredicate, ByteTransform, LoopSpec

FEATURES = ("avx2", "bmi1", "popcnt", "gfni")
PREFIX = "__pare_cv_"


def digest(data):
    return sha256(data).hexdigest()


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def store():
    return Path(os.getenv("PARE_CACHE", "~/.cache/pare")).expanduser().resolve() / "cegis_vec"


@cache
def verifier():
    files = [Path(p.__file__) for p in (antt_cert, cegis_synth, smt_verify)]
    files += [Path(__file__), Path(__file__).with_name("spec.py")]
    files += [antt_cert.ANTT_BIN, antt_cert.ANTT_CORE_BIN]
    files += sorted(antt_cert.X86_MODEL_ANTT.rglob("*.antt"))
    versions = [version(p) for p in ("bitwuzla", "z3-solver", "iced-x86")]
    return digest(encode([versions, [digest(p.read_bytes()) for p in files]]))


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


def _serialize_kernel_for_worker(k):
    s = k.spec
    return encode(
        dict(
            symbol=k.symbol,
            abi_sig=k.abi_sig,
            required_features=list(k.required_features),
            code_bytes=k.code_bytes.hex(),
            code_end=k.code_end,
            code_sha256=digest(k.code_bytes),
            spec=dict(
                kind=s.kind,
                predicate=s.predicate.bits256 if s.predicate is not None else None,
                transform=s.transform.to_bytes().hex() if s.transform is not None else None,
                reduce_op=s.reduce_op,
                param_kind=s.param_kind,
                direction=s.direction,
            ),
        )
    )


def _deserialize_kernel_for_worker(payload):
    d = json.loads(payload)
    sd = d["spec"]
    spec = LoopSpec(
        kind=sd["kind"],
        predicate=BytePredicate(sd["predicate"]) if sd["predicate"] is not None else None,
        transform=ByteTransform(tuple(bytes.fromhex(sd["transform"]))) if sd["transform"] else None,
        reduce_op=sd["reduce_op"],
        param_kind=sd["param_kind"],
        direction=sd["direction"],
    )
    code_bytes = bytes.fromhex(d["code_bytes"])
    code_sha = digest(code_bytes)
    if code_sha != d["code_sha256"]:
        raise ValueError("CEGIS worker code digest mismatch")
    return cegis_synth.SynthesizedKernel(
        spec=spec,
        symbol=d["symbol"],
        abi_sig=d["abi_sig"],
        required_features=tuple(d["required_features"]),
        predicate_plan=None,
        transform_plan=None,
        asm_source="",
        hot_loop_asm="",
        code_bytes=code_bytes,
        code_end=int(d["code_end"]),
        code_sha256=code_sha,
        text_offset_map={},
    )


def _machine_in_process(k):
    # The LLVM guard rules out all shifted overlap. Avoid rerunning the
    # standalone verifier's extra arbitrary-length scalar fallback cases.
    result = smt_verify.verify_kernel_dual_smt(k, lengths=(32,), check_aliasing=False)
    if not result.verified or result.bitwuzla_status != "unsat" or result.z3_status != "unsat":
        raise ValueError(f"CEGIS machine proof failed: {result}")
    if k.spec.kind in ("scan_and_copy", "lane_map"):
        for backend in (smt_verify._BitwuzlaBackend, smt_verify._Z3Backend):
            try:
                status, details = smt_verify._sym_exec_kernel(
                    backend(), k, length=32, dst_base=0x100001, src_base=0x100001
                )
            except AssertionError as exc:
                raise ValueError(f"CEGIS in-place machine proof failed: {exc}") from exc
            if status != "unsat" or not details.get("paths"):
                raise ValueError("CEGIS in-place machine proof failed")
    return digest(k.code_bytes)


def _machine_worker_main():
    """Subprocess worker entry point: emit code digest ONLY after the entire proof passes."""
    try:
        # Disable core dumps so a native solver signal crash never stalls WSL crash capture.
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except (ValueError, OSError):
        pass
    payload = sys.stdin.buffer.read()
    k = _deserialize_kernel_for_worker(payload)
    print(_machine_in_process(k))


def _machine_worker_cmd():
    return [
        sys.executable,
        "-B",
        "-c",
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from pare_x86_cegis_vec.proof import _machine_worker_main; "
        "_machine_worker_main()",
        str(Path(__file__).resolve().parents[1]),
    ]


def machine(k):
    """Fail-closed subprocess-isolated machine-code proof with 1 fresh retry on signal crash."""
    payload = _serialize_kernel_for_worker(k)
    expected_sha = digest(k.code_bytes).encode()
    cmd = _machine_worker_cmd()
    run = subprocess.run(cmd, input=payload, capture_output=True)
    retried = run.returncode < 0
    if retried:
        print(
            f"warning: CEGIS machine verifier terminated by signal {-run.returncode}, "
            "retrying entire proof",
            file=sys.stderr,
        )
        run = subprocess.run(cmd, input=payload, capture_output=True)
    if run.returncode != 0:
        detail = run.stderr.decode(errors="replace").strip()
        raise ValueError(f"CEGIS machine verifier exited {run.returncode}: {detail}")
    if run.stdout.strip() != expected_sha:
        raise ValueError("CEGIS machine verifier returned unexpected digest")
    return retried


def replay(k, root):
    # AnTT deletes old project modules. Never let it mutate another
    # process's model directory, including the standalone test cache.
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        model = Path(tmp)
        for prefix in ("X86.", "native.", "std."):
            for p in antt_cert.GLOBAL_READONLY_CACHE.glob(prefix + "*.oantt"):
                shutil.copyfile(p, model / p.name)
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
    root.mkdir(parents=True, exist_ok=True)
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
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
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
            with tempfile.NamedTemporaryFile(dir=root, delete=False) as out:
                out.write(encode(dict(proof=info, sha256=digest(encode(info)))))
            os.replace(out.name, path)
    return dict(info, cache_hit=hit, certificate_sha256=digest(encode(info)))


def linked(binary):
    """Re-synthesize from the description, then bind the final ELF to the proof."""
    names = subprocess.check_output(["nm", "--defined-only", binary], text=True)
    for line in names.splitlines():
        if not line.strip():
            continue
        sym = line.split()[-1]
        if not sym.startswith(PREFIX):
            continue
        if not re.fullmatch(PREFIX + r"[0-9a-f]_[0-9a-f]{64}", sym):
            raise ValueError("invalid CEGIS symbol")
        info = read(store() / (sym + ".json"))
        k = build(encode(info["spec"]), tuple(info["features"]))
        if k.symbol != sym:
            raise ValueError("unbound CEGIS symbol")
        yield dict(
            symbol=sym[2:],
            cert_key=sym,
            bytes_len=len(k.code_bytes),
            bytes_sha256=k.code_sha256,
            proof=certify(k),
        )


@lru_cache(8)
def inline_certificate(root):
    """Pin all model statements, including both negative CPUID controls."""
    source, names = antt_cert.inline_statements()
    seal = "39e330a7bd98a267bd90302408a9c7de19e660ece58f477a2fe3787ea2b4d5a9"
    key = digest(source.encode() + verifier().encode())
    root.mkdir(parents=True, exist_ok=True)
    path = root / ("inline-" + key + ".json")
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            hashes = json.loads(path.read_bytes())
        else:
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                for prefix in ("X86.", "native.", "std."):
                    for p in antt_cert.GLOBAL_READONLY_CACHE.glob(prefix + "*.oantt"):
                        shutil.copyfile(p, Path(tmp) / p.name)
                passed, axioms, _, hashes, *_ = antt_cert._run_antt_check(
                    "ShortString", source, names, Path(tmp)
                )
            if not passed or axioms != "none":
                raise ValueError("inline AnTT verification failed")
        if digest(encode(hashes)) != seal:
            raise ValueError("inline AnTT statement mismatch")
        if not path.exists():
            with tempfile.NamedTemporaryFile(dir=root, delete=False) as tmp:
                tmp.write(encode(hashes))
            os.replace(tmp.name, path)
    return dict(axioms="none", module="CegisCert.ShortString", statements_sha256=seal)

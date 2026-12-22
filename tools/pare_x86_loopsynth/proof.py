"""Fail-closed proof boundary between IR discovery, assembly and linking."""

from dataclasses import asdict
from functools import lru_cache
import json
import subprocess  # noqa: F401  (tests replace `proof.subprocess.run`)

import z3 as z

from pare_x86_core import cache, elf
from pare_x86_core.solver import Reject, digest, dual, in_child, prove, require  # noqa: F401

from . import smt_verify as machine
from .antt_cert import DEFAULT_CERT_DIR
from .detector import AsciiPredicate
from .synth import (
    compile_ascii_nibble_luts,
    synth_adx_add_carry,
    synth_adx_mul_acc,
    synth_avx2_ascii_mask,
)


@lru_cache(None)
def induction(stride, scan):
    """Local induction step at an arbitrary group, including the last group."""
    i, n, p = z.BitVecs("i n p", 64)
    size = 1 if scan else 8
    end = i + stride
    pre = z.And(
        z.ULT(i, n), z.ULE(n, ((1 << 63) - 1) // size), i % stride == 0, n % stride == 0
    )
    errors = [z.UGT(end, n), z.ULE(end, i), (end == n) != z.UGE(end, n)]
    for lane in range(stride):
        errors.extend(
            [
                z.UGE(i + lane, n),
                p + (i + lane) * size != p + i * size + lane * size,
                (i | lane) != i + lane,
            ]
        )
    if scan:
        # A prefix with i successes followed by failure resumes at i.
        # A complete prefix resumes on the last known successful byte.
        m = z.BitVec("first_failure_or_length", 64)
        resume = z.If(m == n, n - 1, m)
        errors.append(
            z.And(
                z.ULE(m, n),
                z.Or(z.UGE(resume, n), z.If(m == n, resume + 1, resume) != m),
            )
        )
        errors.append(z.And(z.ULE(i, n - 32), z.UGE(n, 32), z.UGE(i + 31, n)))
    else:
        # Both modular differences must cover the full byte interval.
        span = n * 8
        delta = z.BitVec("q_minus_p", 64)
        guard = z.And(z.UGE(-delta, span), z.UGE(delta, span))
        x, y = z.BitVecs("x y", 64)
        errors.append(z.And(guard, z.ULT(x, span), z.ULT(y, span), x - y == delta))
    return prove(
        z.And(pre, z.Or(*errors)), "induction, bounds, exits and addressing", fixed=True
    )


# Hashes of reviewed instruction certificates, independent of writable caches.
CERTS = {
    "adx_add_carry": (
        "pare_adx_add_carry_u8",
        "3a6ee77017498e944b0c39aa0b589e66829666ab0a2ea4b33df18144791ab94e",
    ),
    "adx_mul_acc": (
        "pare_adx_mul_acc_u8",
        "bc5011a601aee9e82bbfcb9afdfc65bdfe9df96a02552e00bedf073514fedb17",
    ),
    "avx2_ascii_mask": (
        "pare_avx2_ascii_find_first_mismatch_655fd0143b",
        "82ade8a86093ea0b75c833f1b406914de388820d731cb070199a68ff8d56c79c",
    ),
}
# All bytes except the two variable tables. Includes branches, RIP-relative
# addressing, the scalar tail, the padding and the 0x0f mask.
AVX = {
    (
        "all_match",
        False,
    ): "d74b9ab982cc6d495d9d50a775e23351347a80155c1168b1c2b75da10258f626",
    (
        "all_match",
        True,
    ): "9a2298dfd23fd74a0beeaaa63b689abb57ff1d42a996e237a341b2f2feebc270",
    (
        "find_first_mismatch",
        False,
    ): "50a2bdf17c6a7094f73efd73476296124eb3863f2c1a0bbae8874d95ef74aa6b",
    (
        "find_first_mismatch",
        True,
    ): "aeea3e9311c4af22e89377e793089ef3fc4685768f9286688a8c0e163dc06799",
}


@lru_cache(256)
def synth(spec):
    if isinstance(spec, AsciiPredicate):
        lo, hi, invert = compile_ascii_nibble_luts(spec)
        key = json.dumps(
            [spec.mode, lo.hex(), hi.hex(), invert], separators=(",", ":")
        ).encode()
        return synth_avx2_ascii_mask(spec, "__pare_ls_avx2_" + digest(key))
    fn = {"adx_mul_acc": synth_adx_mul_acc, "adx_add_carry": synth_adx_add_carry}[spec]
    return fn(symbol="__pare_ls_" + spec)


def attestation(k, spec):
    file, seal = CERTS[k.family]
    data = (DEFAULT_CERT_DIR / (file + ".antt_cert.json")).read_bytes()
    if digest(data) != seal:
        raise ValueError("AnTT certificate digest mismatch")
    cert = json.loads(data)
    if not cert["passed"] or cert["axioms"] != "none" or not cert["statement_hashes"]:
        raise ValueError("unproved AnTT statements")
    encodings = cert["certified_instructions"]
    expected = cert["kernel_code_sha256"]
    if isinstance(spec, AsciiPredicate):
        lo, hi, _ = compile_ascii_nibble_luts(spec)
        if spec.mode == "all_match":
            encodings.pop("tzcnt edx, edx")
        if (
            digest(k.code_bytes[:-32]) != AVX[spec.mode, spec.non_ascii_match]
            or k.code_bytes[-32:] != lo + hi
        ):
            raise ValueError("AVX2 template or LUT mismatch")
        expected = digest(k.code_bytes)
    actual = {k.code_bytes[i.ip : i.next_ip].hex() for i in k.decode_instructions()}
    if (
        not set(encodings.values()) <= actual
        or k.code_sha256 != expected
        or digest(k.code_bytes) != expected
    ):
        raise ValueError("certified machine code mismatch")
    return dict(
        module=cert["module"],
        certificate_sha256=seal,
        axioms="none",
        statements=cert["statement_hashes"],
        encodings=encodings,
    )


def replay_antt(k, proof, root):
    """Serialize the model cache, whose LoopCert namespace is shared."""
    from .antt_cert import certify_adx_bmi2_kernel, certify_avx2_mask_kernel

    run = (
        certify_avx2_mask_kernel
        if k.family == "avx2_ascii_mask"
        else certify_adx_bmi2_kernel
    )
    with cache.locked(root / "model"):
        replay = run(k, cert_dir=None, cache_dir=root / "model")
    if (
        not replay.passed
        or replay.axioms != "none"
        or replay.module_name != proof["module"]
        or replay.kernel_code_sha256 != k.code_sha256
        or replay.certified_instructions != proof["encodings"]
        or replay.statement_hashes != proof["statements"]
    ):
        raise ValueError("AnTT statement replay mismatch")


# Every kernel is proved for all lengths; these are where a counterexample is looked for.
ADX_CHECKED_LENGTHS = (0, 1, 7, 8, 9, 16, 24, 25)
AVX2_CHECKED_LENGTHS = (0, 1, 31, 32, 33, 64, 65)


def check_machine(k, spec):
    if isinstance(spec, AsciiPredicate):
        yield machine.verify_ascii_nibble_lut_universal(spec)
        yield machine.verify_avx2_ascii_mask(k, spec, lengths=AVX2_CHECKED_LENGTHS)
    else:
        verify = machine.verify_adx_mul_acc if k.family == "adx_mul_acc" else machine.verify_adx_add_carry
        for alias in ("same_base", "disjoint"):
            yield verify(k, lengths=ADX_CHECKED_LENGTHS, aliasing=alias)


def _worker(data, expected):
    """Runs in the child: prove the kernel synthesized here, if it is the expected one."""
    spec = AsciiPredicate(**data) if isinstance(data, dict) else data
    k = synth(spec)
    require(digest(k.code_bytes) == expected, "worker synthesized a different kernel")
    for result in check_machine(k, spec):
        require(result.verified and result.bitwuzla_status == result.z3_status == "unsat",
                f"machine verification failed: {result}")
    return expected


def certify(spec):
    """Replay on cold miss. A cache entry cannot authorize different code."""
    k = synth(spec)
    proof = attestation(k, spec)
    root = cache.cache_root("loopsynth")
    verifier = cache.verifier_digest(__file__, ("smt_verify.py", "proof.py", "antt_cert.py", "synth.py", "detector.py"))
    scan = isinstance(spec, AsciiPredicate)
    info = dict(
        symbol=k.symbol,
        abi=k.abi_sig,
        sha256=k.code_sha256,
        size=len(k.code_bytes),
        family=k.family,
        antt=proof,
        verifier_sha256=verifier,
        machine=dict(bitwuzla="unsat", z3="unsat"),
        decoded_lengths=list(AVX2_CHECKED_LENGTHS if scan else ADX_CHECKED_LENGTHS),
        all_lengths=True,
        predicate=asdict(spec) if scan else None,
    )
    path = root / (k.code_sha256 + "-" + verifier + ".json")
    expected = json.dumps(info, sort_keys=True).encode()
    with cache.locked(path):
        hit = path.exists()
        if hit:
            if path.read_bytes() != expected:
                raise ValueError("invalid LoopSynth proof cache")
        else:
            replay_antt(k, proof, root)
            out, _ = in_child(
                "import json\nfrom pare_x86_loopsynth.proof import _worker\nprint(_worker(*json.load(sys.stdin)))",
                json.dumps([info["predicate"] or spec, k.code_sha256]).encode(), "LoopSynth verifier")
            require(out.strip() == k.code_sha256.encode(), "machine worker digest mismatch")
            cache.publish(path, expected)
    return dict(info, cache_hit=hit)


def embed(kernels, path):
    return elf.embed(kernels, path)


def _linked_spec(symbol, code):
    """The predicate of a scan is read off its two tables, even in a transitive rlib."""
    if not symbol.startswith("__pare_ls_avx2_"):
        return symbol.removeprefix("__pare_ls_")
    bits = sum(((code[-32 + (i & 15)] >> (i >> 4)) & 1) << i for i in range(128))
    modes = [key for key, h in AVX.items() if h == digest(code[:-32])]
    if len(modes) != 1:
        raise ValueError(f"unexpected linked loop kernel bytes for {symbol!r}")
    ((mode, inverted),) = modes
    return AsciiPredicate(bits ^ ((1 << 128) - 1 if inverted else 0), inverted, mode)


def linked(binary):
    """Audit every `__pare_ls_*` symbol of a linked binary against its certified bytes."""
    def resolve(symbol, code):
        spec = _linked_spec(symbol, code)
        return synth(spec), lambda: certify(spec)

    return elf.audit(binary, "__pare_ls_", "loop", resolve)

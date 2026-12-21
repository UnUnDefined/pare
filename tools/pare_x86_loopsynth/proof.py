"""Fail-closed proof boundary between IR discovery, assembly and linking."""

from dataclasses import asdict
import fcntl
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile
import sys

import bitwuzla as bz
import z3 as z

from . import smt_verify as machine
from .antt_cert import DEFAULT_CERT_DIR
from .detector import AsciiPredicate
from .synth import (
    compile_ascii_nibble_luts,
    synth_adx_add_carry,
    synth_adx_mul_acc,
    synth_avx2_ascii_mask,
)


def digest(data):
    return sha256(data).hexdigest()


class Reject(ValueError):
    """An unsupported shape or an unproved candidate."""


def require(test, why="unsupported shape"):
    if not test:
        raise Reject(why)


@lru_cache(512)
def dual(query, fixed):
    """A native solver crash must not terminate rustc or authorize a rewrite."""
    result = worker("query", [query, fixed])
    require(result["smt2_sha256"] == digest(query.encode()), "worker query mismatch")
    return result


def worker(kind, payload):
    run = subprocess.run(
        [sys.executable, "-B", "-c",
         "import sys,resource; resource.setrlimit(resource.RLIMIT_CORE,(0,0)); "
         "sys.path.insert(0,sys.argv[1]); from pare_x86_loopsynth.proof import worker_main; worker_main()",
         str(Path(__file__).resolve().parents[1])],
        input=json.dumps([kind, payload]), capture_output=True, text=True, timeout=900 if kind=="machine" else 30,
    )
    if run.returncode:
        raise ValueError(f"LoopSynth {kind} worker exited {run.returncode}: {run.stderr[-1500:]}")
    return json.loads(run.stdout)


def worker_main():
    kind, payload = json.load(sys.stdin)
    if kind == "query":
        print(json.dumps(solve(*payload)))
        return
    require(kind == "machine")
    data, expected = payload
    spec = AsciiPredicate(**data) if isinstance(data, dict) else data
    k = synth(spec)
    require(digest(k.code_bytes) == expected)
    for result in check_machine(k, spec):
        require(result.verified and result.bitwuzla_status == result.z3_status == "unsat",
                f"machine verification failed: {result}")
    print(json.dumps(expected))


def solve(query, fixed):
    """Both solvers consume the same closed QF_BV counterexample query."""
    solver = z.SolverFor("QF_BV")
    solver.set(timeout=3000)
    solver.from_string(query)
    opts = bz.Options()
    if not fixed:
        opts.set(bz.Option.TIME_LIMIT_PER, 10000)
    tm = bz.TermManager()
    parser = bz.Parser(tm, opts, "smt2")
    parser.parse(query, parse_only=True, parse_file=False)
    b, s = str(parser.bitwuzla().check_sat()), str(solver.check())
    return dict(bitwuzla=b, z3=s, smt2_sha256=digest(query.encode()))


def prove(bad, name, *, fixed=False):
    solver = z.Solver()
    solver.add(bad)
    result = dual("(set-logic QF_BV)\n" + solver.sexpr(), fixed)
    require(result["bitwuzla"] == result["z3"] == "unsat", f"{name}: {result}")
    return dict(property=name, **result)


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


@lru_cache(None)
def schedule(spec):
    """Prove the counter invariant of each pinned machine template.

    The decoded one-group and tail executions supply the data step. Check
    their composition at arbitrary group indices, including the OF written
    by DEC between MAC groups. i and n are in elements, not bytes.
    """
    k = synth(spec)
    insns = k.decode_instructions()
    jumps = [
        j
        for j, x in enumerate(insns)
        if x.is_jcc_short_or_near and x.near_branch_target < x.ip
    ]
    if len(jumps) != 2:
        raise ValueError("unexpected machine loop count")
    hot, tail = jumps
    op = machine.iced.Mnemonic
    i, n = z.BitVecs("group n", 64)
    vec = isinstance(spec, AsciiPredicate)
    width = 32 if vec else 8
    limit = 4096 if vec else (1 << 60) - 1
    chunks = z.LShR(n, width.bit_length() - 1)
    rem = n & (width - 1)
    j = i * width
    end = j + width
    failures = [chunks * width + rem != n, z.UGE(rem, width)]
    if vec:
        if (
            insns[hot].mnemonic != op.JBE
            or insns[tail].mnemonic != op.JB
            or insns[hot - 2].immediate(1) != width
            or insns[tail - 2].mnemonic != op.INC
        ):
            raise ValueError("unexpected scan latch")
        failures.extend(
            [
                z.UGE(n, width) != (chunks != 0),
                z.And(z.ULT(i, chunks), z.ULE(end, n - width) != (i + 1 != chunks)),
                z.And(
                    z.ULT(i, rem), z.ULT(chunks * width + i + 1, n) != (i + 1 != rem)
                ),
            ]
        )
    else:
        for branch, count, step in [(hot, chunks, width), (tail, rem, 1)]:
            if (
                insns[branch].mnemonic != op.JNE
                or insns[branch - 1].mnemonic != op.DEC
                or any(
                    x.mnemonic != op.LEA or x.memory_displacement != step * 8
                    for x in insns[branch - 3 : branch - 1]
                )
            ):
                raise ValueError("unexpected limb latch")
            left = count - i
            failures.append(
                z.And(
                    z.ULT(i, count),
                    z.Or(left == 1 << 63, (left - 1 != 0) != (i + 1 != count)),
                )
            )
    failures.extend(
        [
            z.And(z.ULT(i, chunks), z.Or(z.ULE(end, j), z.UGT(end, n))),
            z.And(z.ULT(i, rem), z.UGE(chunks * width + i, n)),
        ]
    )
    return prove(
        z.And(z.ULE(n, limit), z.Or(*failures)),
        "decoded group and tail counters",
        fixed=True,
    )


def replay_antt(k, proof, root):
    """Serialize the model cache, whose LoopCert namespace is shared."""
    from .antt_cert import certify_adx_bmi2_kernel, certify_avx2_mask_kernel

    run = (
        certify_avx2_mask_kernel
        if k.family == "avx2_ascii_mask"
        else certify_adx_bmi2_kernel
    )
    with (root / "model.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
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


ADX_CHECKED_LENGTHS = (0, 1, 7, 8, 9, 16, 24, 25)
AVX2_CHECKED_LENGTHS = (0, 1, 31, 32, 33, 64, 65)


def check_machine(k, spec):
    if isinstance(spec, AsciiPredicate):
        yield machine.verify_ascii_nibble_lut_universal(spec)
        yield machine.verify_avx2_ascii_mask(
            k, spec, lengths=AVX2_CHECKED_LENGTHS
        )
    else:
        verify = machine.verify_adx_add_carry
        if k.family == "adx_mul_acc":
            verify = machine.verify_adx_mul_acc
            yield machine.verify_no_carry_overflow_lemma()
        for alias in ("same_base", "disjoint"):
            yield verify(k, lengths=ADX_CHECKED_LENGTHS, aliasing=alias)


def certify(spec):
    """Replay on cold miss. A cache entry cannot authorize different code."""
    k = synth(spec)
    proof = attestation(k, spec)
    root = Path(os.getenv("PARE_CACHE", "~/.cache/pare")).expanduser() / "loopsynth"
    root.mkdir(parents=True, exist_ok=True)
    verifier = digest(Path(machine.__file__).read_bytes() + Path(__file__).read_bytes())
    info = dict(
        symbol=k.symbol,
        abi=k.abi_sig,
        sha256=k.code_sha256,
        size=len(k.code_bytes),
        family=k.family,
        antt=proof,
        verifier_sha256=verifier,
        machine=dict(bitwuzla="unsat", z3="unsat"),
        decoded_lengths=(
            list(AVX2_CHECKED_LENGTHS)
            if isinstance(spec, AsciiPredicate)
            else list(ADX_CHECKED_LENGTHS)
        ),
        counter_proof=schedule(spec),
        predicate=asdict(spec) if isinstance(spec, AsciiPredicate) else None,
    )
    path = root / (k.code_sha256 + "-" + verifier + ".json")
    expected = json.dumps(info, sort_keys=True).encode()
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        hit = path.exists()
        if hit:
            if path.read_bytes() != expected:
                raise ValueError("invalid LoopSynth proof cache")
        else:
            replay_antt(k, proof, root)
            actual = worker("machine", [info["predicate"] or spec, k.code_sha256])
            require(actual == k.code_sha256, "machine worker digest mismatch")
            with tempfile.NamedTemporaryFile(dir=root, delete=False) as tmp:
                tmp.write(expected)
            os.replace(tmp.name, path)
    return dict(info, cache_hit=hit)


def embed(kernels, path):
    lines = ['.section .note.GNU-stack,"",@progbits']
    for sym, k in sorted(kernels.items()):
        lines += [
            f'.section .text.{sym},"axG",@progbits,{sym},comdat',
            ".p2align 5",
            f".weak {sym}",
            f".hidden {sym}",
            f".type {sym},@function",
            f"{sym}:",
            ".byte " + ",".join(map(str, k.code_bytes)),
            f".size {sym},.-{sym}",
        ]
    subprocess.run(
        ["as", "--64", "-o", path], input=("\n".join(lines) + "\n").encode(), check=True
    )
    for sym, k in kernels.items():
        out = path.with_suffix(".bin")
        subprocess.run(
            ["objcopy", "-O", "binary", "-j", ".text." + sym, path, out], check=True
        )
        raw = out.read_bytes()
        if raw != k.code_bytes:
            raise ValueError("embedded leaf bytes mismatch")


def linked(binary):
    """Recover the predicate from linked bytes, even for transitive rlibs."""
    import kernel

    names = subprocess.check_output(["nm", "-S", "--defined-only", binary], text=True)
    data = binary.read_bytes()
    for line in names.splitlines():
        fields = line.split()
        if len(fields) != 4 or not fields[-1].startswith("__pare_ls_"):
            continue
        sym = fields[-1]
        code = kernel.extract(data, sym.encode(), int(fields[1], 16)).code
        if sym.startswith("__pare_ls_avx2_"):
            bits = sum(
                ((code[-32 + (i & 15)] >> (i >> 4)) & 1) << i for i in range(128)
            )
            modes = [key for key, h in AVX.items() if h == digest(code[:-32])]
            ((mode, inv),) = modes
            spec = AsciiPredicate(bits ^ ((1 << 128) - 1 if inv else 0), inv, mode)
        else:
            spec = sym.removeprefix("__pare_ls_")
        k = synth(spec)
        if k.symbol != sym or code != k.code_bytes:
            raise ValueError("unexpected linked loop kernel")
        info = certify(spec)
        yield dict(
            symbol=sym,
            cert_key=sym,
            bytes_len=len(code),
            bytes_sha256=k.code_sha256,
            proof=info,
        )

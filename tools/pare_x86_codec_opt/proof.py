"""Fail-closed proof boundary of the codec optimizer.

The interface of `pare_x86_math_synth/proof.py`, so the driver can use it the same way:

    synth(spec)            the kernel for a spec, or for a `__pare_co_*` / `__pare_ms_crc32_*` symbol
    certify(spec)          prove it, or raise; returns the evidence
    embed(kernels, obj)    hidden weak COMDAT object holding the exact certified bytes
    linked(binary)         audit every `__pare_co_*` symbol of a linked ELF file

`certify` of a match-copy kernel, on a cold cache:

  1. the committed AnTT certificate must carry the pinned SHA-256, name this
     kernel's code hash and this module's regenerated statement text;
  2. AnTT is run again (`antt check`, then `antt-core`): `axioms: none`;
  3. a child process decodes the submitted bytes and runs the bounded and the
     inductive argument of `smt_verify.py`; every query `unsat` in Bitwuzla and Z3.

A CRC spec is certified by `pare_x86_math_synth.proof.certify`; this module adds
nothing to that proof and takes nothing away.

The cache.  A hit skips steps 2 and 3.  An entry is keyed by the kernel bytes, the
sources of the verifier, both solvers' versions and the model revision, and
carries an HMAC under a key kept outside the cache directory.  Write access to
`$PARE_CACHE` alone therefore cannot plant an entry.  Someone who can read the key
can: a cache is a convenience, and `certify(spec, fresh=True)` ignores it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
import hmac
import json
import os
from pathlib import Path
import re
import secrets
from typing import Dict, Iterator, Mapping, Union

import bitwuzla
import z3

from pare_x86_core import cache, elf
from pare_x86_core.solver import Reject, digest, in_child
from pare_x86_math_synth import proof as math_proof
from pare_x86_math_synth.proof import Crc32Spec

from . import antt_cert, smt_verify
from .lz77_synth import CodecKernel, SYMBOL_AVX2, SYMBOL_SSE, synth_lz77_copy_avx2, synth_lz77_copy_sse

PREFIX = "__pare_co_"


@dataclass(frozen=True)
class CopySpec:
    """The overlapping match copy, for one instruction set."""

    variant: str = "avx2"          # "avx2" | "ssse3"

    def __post_init__(self) -> None:
        if self.variant not in ("avx2", "ssse3"):
            raise ValueError(f"unsupported copy variant {self.variant!r}")

    @property
    def symbol(self) -> str:
        return SYMBOL_AVX2 if self.variant == "avx2" else SYMBOL_SSE

    @property
    def abi_sig(self) -> str:
        return "void(*mut u8, u64, u64)"


CodecSpec = Union[CopySpec, Crc32Spec]

# family -> SHA-256 of the committed AnTT certificate file
CERTS: Dict[str, str] = {
    "lz77_copy_avx2": "b94b58b3432014d4ee0240c87f972bf18a4f6f98fb6746825e3241c62e36a54b",
    "lz77_copy_ssse3": "051c43a4c317d23fd4bc6fbdaf0590bfa92a82614a4b42f55a87756b40fb2d53",
}


def normalize_spec(spec: Union[CodecSpec, str]) -> CodecSpec:
    if isinstance(spec, (CopySpec, Crc32Spec)):
        return spec
    if spec == SYMBOL_AVX2:
        return CopySpec("avx2")
    if spec == SYMBOL_SSE:
        return CopySpec("ssse3")
    if isinstance(spec, str) and spec.startswith("__pare_ms_crc32_"):
        found = math_proof.spec_from_symbol(spec)
        if isinstance(found, Crc32Spec):
            return found
    raise ValueError(f"unsupported codec spec: {spec!r}")


@lru_cache(None)
def synth(spec: Union[CodecSpec, str]):
    s = normalize_spec(spec)
    if isinstance(s, Crc32Spec):
        return math_proof.synth(s)
    return synth_lz77_copy_avx2() if s.variant == "avx2" else synth_lz77_copy_sse()


# ---------------------------------------------------------------------------
# AnTT
# ---------------------------------------------------------------------------


def attestation(k: CodecKernel) -> Dict[str, object]:
    """The committed certificate, if it is the pinned file and is about this kernel."""
    path = antt_cert.DEFAULT_CERT_DIR / f"{k.family}.antt_cert.json"
    data = path.read_bytes()
    if digest(data) != CERTS.get(k.family):
        raise ValueError("AnTT certificate digest mismatch")
    cert = json.loads(data)
    text, count = antt_cert.module_text(k)
    if (cert.get("passed") is not True or cert.get("axioms") != "none"
            or cert.get("kernel_code_sha256") != k.code_sha256
            or cert.get("module_sha256") != digest(text.encode())
            or cert.get("statements") != count
            or not re.fullmatch(r"[0-9a-f]{64}", str(cert.get("statement_hash")))):
        raise ValueError("AnTT certificate is not about this kernel")
    return dict(module=cert["module"], certificate_sha256=CERTS[k.family], axioms="none",
                statements=count, statement_hash=cert["statement_hash"],
                module_sha256=cert["module_sha256"], model_rev=cert["model_rev"],
                states="each instruction decodes in the model; nothing about execution")


def replay_antt(k: CodecKernel, proof: Mapping[str, object], root: Path) -> None:
    with cache.locked(root / "antt"):
        replay = antt_cert.certify_decode(k, workdir=root / ("antt-" + k.family))
    if (not replay.passed or replay.axioms != "none"
            or replay.kernel_code_sha256 != k.code_sha256
            or replay.module_sha256 != proof["module_sha256"]
            or replay.statement_hash != proof["statement_hash"]):
        raise ValueError("AnTT replay mismatch: " + replay.detail[:200])


# ---------------------------------------------------------------------------
# SMT, in a child
# ---------------------------------------------------------------------------


def _verify_decoded(symbol: str, code: bytes) -> Dict[str, object]:
    """Verify the submitted bytes, whatever local synthesis would have produced."""
    result = smt_verify.verify_lz77_kernel(synth(symbol), code=code)
    if not result.verified or (result.bitwuzla_status, result.z3_status) != ("unsat", "unsat"):
        raise ValueError(f"machine verification failed: {result.details}")
    return dict(sha256=digest(code), **{key: result.details[key] for key in ("queries", "method", "transcript_sha256")})


def _isolated_check(k: CodecKernel) -> Dict[str, object]:
    # A solver crash in the child cannot publish an entry or take the build down.
    out, _ = in_child("import json\nfrom pare_x86_codec_opt.proof import _verify_decoded\n"
                      "print(json.dumps(_verify_decoded(sys.argv[1], sys.stdin.buffer.read())))",
                      k.code_bytes, "codec verifier", (k.symbol,))
    evidence = json.loads(out)
    if evidence.get("sha256") != k.code_sha256:
        raise ValueError("codec verifier returned a different kernel")
    return evidence


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------


def _key() -> bytes:
    path = Path(os.getenv("PARE_CODEC_OPT_KEY", "~/.config/pare/codec_opt.key")).expanduser()
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as out:
            out.write(secrets.token_bytes(32))
    data = path.read_bytes()
    if len(data) < 32:
        raise ValueError("codec proof cache key is too short")
    return data


def certify(spec: Union[CodecSpec, str], *, fresh: bool = False) -> Dict[str, object]:
    """Evidence for one kernel.  Raises unless every step succeeds."""
    s = normalize_spec(spec)
    if isinstance(s, Crc32Spec):
        return dict(math_proof.certify(s), certified_by="pare_x86_math_synth.proof.certify")
    k = synth(s)
    if digest(k.code_bytes) != k.code_sha256:
        raise ValueError("kernel code SHA-256 mismatch")
    proof = attestation(k)
    root = cache.cache_root("codec_opt")
    verifier = cache.verifier_digest(
        __file__, ("smt_verify.py", "proof.py", "antt_cert.py", "lz77_synth.py"),
        z3.get_version_string(), str(bitwuzla.version()), antt_cert._model_rev())
    info: Dict[str, object] = dict(
        symbol=k.symbol, abi=s.abi_sig, sha256=k.code_sha256, size=len(k.code_bytes),
        family=k.family, required_features=list(k.required_features), antt=proof,
        verifier_sha256=verifier, spec=asdict(s),
        contract="dist + len <= 2^64 - 1; kernel image disjoint from the destination",
    )
    path = root / f"{k.code_sha256}-{verifier}.json"
    key = _key()
    with cache.locked(path):
        hit = path.exists() and not fresh
        if hit:
            stored = json.loads(path.read_bytes())
            body = json.dumps(stored.get("info"), sort_keys=True).encode()
            good = hmac.compare_digest(str(stored.get("mac")),
                                       hmac.new(key, body, sha256).hexdigest())
            public = {n: v for n, v in (stored.get("info") or {}).items() if n != "machine"}
            if not good or public != info:
                raise ValueError("invalid codec proof cache entry")
            info = stored["info"]
        else:
            replay_antt(k, proof, root)
            evidence = _isolated_check(k)
            info["machine"] = dict(bitwuzla="unsat", z3="unsat", **evidence)
            body = json.dumps(info, sort_keys=True).encode()
            record = dict(info=info, mac=hmac.new(key, body, sha256).hexdigest())
            cache.publish(path, json.dumps(record, sort_keys=True).encode())
    return dict(info, cache_hit=hit)


# ---------------------------------------------------------------------------
# Object file and linked binary
# ---------------------------------------------------------------------------


def embed(kernels: Mapping[str, object], path: Union[str, Path]) -> Path:
    """Assemble the kernels into a hidden weak COMDAT object and read the bytes back."""
    return elf.embed({symbol: item if hasattr(item, "code_bytes") else synth(item)
                      for symbol, item in kernels.items()}, path)


def linked(binary: Union[str, Path]) -> Iterator[Dict[str, object]]:
    """Every `__pare_co_*` symbol of a linked ELF file must be the certified bytes."""
    return elf.audit(binary, PREFIX, "codec",
                     lambda symbol, code: (synth(symbol), lambda: certify(symbol)))


__all__ = ["CodecSpec", "CopySpec", "Crc32Spec", "Reject", "certify", "embed", "linked",
           "normalize_spec", "synth"]

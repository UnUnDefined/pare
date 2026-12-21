"""Fail-closed proof boundary between LLVM-23 IR discovery, synthesis, assembly, and linking.

Matches `tools/pare_x86_math_synth/proof.py` so `pare_llvm_driver.py` wires it directly:
  * `synth(spec)` -> synthesizes hidden `__pare_bp_*` machine-code kernel (`BitKernel`)
  * `certify(spec)` -> runs Anthropic `x86-model/x86/antt` (`axioms: none`, checked by
    BOTH `antt` and `antt-core --allow-native-ext nat --hashes`), runs isolated
    dual-solver `Bitwuzla + Z3` decoded machine-code verification (`smt_verify.py`)
    inside a memory-bounded worker subprocess, and persists a tamper-evident
    `fcntl`-locked disk cache entry.
  * `embed(kernels, obj_path)` -> compiles hidden 32-byte-aligned weak COMDAT `.o`
    object and verifies exact section bytes & SHA-256 via `objcopy`.
  * `linked(binary_path)` -> audits every `__pare_bp_*` symbol in a linked ELF
    executable against exact certified machine-code bytes & SHA-256.
"""

from __future__ import annotations

from dataclasses import asdict, replace
import fcntl
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import resource
import signal
import subprocess
import sys
import tempfile
from typing import Dict, Iterator, Mapping, Optional, Tuple, Union

import z3 as z

from . import smt_verify as machine
from .antt_cert import DEFAULT_CERT_DIR, certify_kernel_antt
from .synth import (
    BitKernel,
    BitPackSpec,
    BitPermSpec,
    BitSpec,
    BitUnpackSpec,
    synth_kernel,
)


def digest(data: bytes) -> str:
    return sha256(data).hexdigest()


class Reject(ValueError):
    """An unsupported IR shape or an unproved candidate."""


def require(test: bool, why: str = "unsupported shape") -> None:
    if not test:
        raise Reject(why)


# ===========================================================================
# Symbol Parsing & Serialization
# ===========================================================================

_RE_PACK_SYM = re.compile(
    r"^__pare_bp_pack_k(1|2|4)_(lsb|msb)_(raw|val)_b(0|1)g(0|1)_([0-9a-f]{12})$"
)
_RE_UNPACK_SYM = re.compile(
    r"^__pare_bp_unpack_k(1|2|4)_(lsb|msb)_(bmi2|avx2)_([0-9a-f]+)$"
)
_RE_PERM_SYM = re.compile(
    r"^__pare_bp_perm_(fwd|rev)_(gfni|avx2)_([0-9a-f]{16})_([0-9a-f]{2})$"
)


def spec_from_symbol(sym: str, code_bytes: Optional[bytes] = None) -> BitSpec:
    """Reconstruct exact `BitSpec` from a `__pare_bp_*` ELF symbol (and code bytes for Pack LUT)."""
    if m := _RE_PERM_SYM.fullmatch(sym):
        return BitPermSpec(
            matrix_qword=int(m.group(3), 16),
            imm8=int(m.group(4), 16),
            reverse_bytes=(m.group(1) == "rev"),
            use_gfni=(m.group(2) == "gfni"),
        )
    if m := _RE_UNPACK_SYM.fullmatch(sym):
        k = int(m.group(1))
        alpha_raw = bytes.fromhex(m.group(4))
        if len(alpha_raw) != (1 << k):
            raise ValueError(f"alphabet length mismatch in symbol {sym!r}")
        return BitUnpackSpec(
            k=k,
            bit_order=m.group(2),
            alphabet=tuple(alpha_raw),
            use_bmi2=(m.group(3) == "bmi2"),
        )
    if m := _RE_PACK_SYM.fullmatch(sym):
        if code_bytes is None or len(code_bytes) < 256:
            raise ValueError(f"code_bytes required to reconstruct BitPackSpec LUT for {sym!r}")
        lut_raw = code_bytes[-256:]
        if sha256(lut_raw).hexdigest()[:12] != m.group(6):
            raise ValueError(f"embedded LUT hash mismatch for {sym!r}")
        return BitPackSpec(
            k=int(m.group(1)),
            bit_order=m.group(2),
            lut=tuple(lut_raw),
            has_validation=(m.group(3) == "val"),
            use_bmi2=(m.group(4) == "1"),
            use_gfni=(m.group(5) == "1"),
        )
    raise ValueError(f"unknown BitPack symbol: {sym!r}")


def spec_to_json_dict(spec: BitSpec) -> Dict[str, object]:
    if isinstance(spec, BitPackSpec):
        return {"kind": "bitpack", **asdict(spec)}
    if isinstance(spec, BitUnpackSpec):
        return {"kind": "bitunpack", **asdict(spec)}
    if isinstance(spec, BitPermSpec):
        return {"kind": "bitperm", **asdict(spec)}
    raise TypeError(f"unsupported BitSpec: {spec!r}")


def spec_from_json_dict(d: Mapping[str, object]) -> BitSpec:
    kind = d["kind"]
    if kind == "bitpack":
        return BitPackSpec(
            k=int(d["k"]),
            bit_order=str(d["bit_order"]),
            lut=tuple(int(x) for x in d["lut"]),  # type: ignore[arg-type]
            has_validation=bool(d["has_validation"]),
            use_bmi2=bool(d["use_bmi2"]),
            use_gfni=bool(d["use_gfni"]),
        )
    if kind == "bitunpack":
        return BitUnpackSpec(
            k=int(d["k"]),
            bit_order=str(d["bit_order"]),
            alphabet=tuple(int(x) for x in d["alphabet"]),  # type: ignore[arg-type]
            use_bmi2=bool(d["use_bmi2"]),
        )
    if kind == "bitperm":
        return BitPermSpec(
            matrix_qword=int(d["matrix_qword"]),
            imm8=int(d["imm8"]),
            reverse_bytes=bool(d["reverse_bytes"]),
            use_gfni=bool(d["use_gfni"]),
        )
    raise ValueError(f"unknown BitSpec kind: {kind!r}")


def normalize_spec(spec: Union[BitSpec, str]) -> BitSpec:
    if isinstance(spec, (BitPackSpec, BitUnpackSpec, BitPermSpec)):
        return spec
    if isinstance(spec, str):
        return spec_from_symbol(spec)
    raise ValueError(f"unsupported BitPack spec: {spec!r}")


# ===========================================================================
# Dual-Solver Helper for IR & Alias/Induction Lemmas
# ===========================================================================


@lru_cache(512)
def dual(query: str, timeout_ms: int = 10000) -> Dict[str, str]:
    """Run BOTH Bitwuzla and Z3 on the exact same closed QF_BV query."""
    bz_st, z3_st = machine.dual_solve_smt2(query, timeout_ms=timeout_ms)
    return dict(bitwuzla=bz_st, z3=z3_st, smt2_sha256=digest(query.encode()))


def prove(bad: z.BoolRef, name: str) -> Dict[str, str]:
    solver = z.Solver()
    solver.add(bad)
    smt2 = "(set-logic QF_BV)\n" + solver.sexpr()
    res = dual(smt2)
    require(res["bitwuzla"] == res["z3"] == "unsat", f"{name}: {res}")
    return dict(property=name, **res)


@lru_cache(None)
def _offset_bounds() -> Dict[str, str]:
    # Generalize both buffers to an arbitrary base and byte length. Prove
    # the bridge from byte offsets to addresses separately so the solver
    # need not bit-blast two unrelated additions into the alias query.
    base, size, offset = z.BitVecs("base size offset", 64)
    end, addr = base + size, base + offset
    return prove(z.And(z.UGE(end, base), z.ULT(offset, size),
                       z.Or(z.ULT(addr, base), z.UGE(addr, end))), "offset_bounds")


@lru_cache(None)
def induction_disjoint(in_stride: int, out_stride: int, allow_equal: bool = False) -> Dict[str, str]:
    """Prove 64-bit bounds, non-overflow, and runtime overlap guard soundness."""
    n, dst, src = z.BitVecs("n dst src", 64)
    in_sh = in_stride.bit_length() - 1
    out_sh = out_stride.bit_length() - 1
    in_bytes = (n << z.BitVecVal(in_sh, 64)) if in_sh > 0 else n
    out_bytes = (n << z.BitVecVal(out_sh, 64)) if out_sh > 0 else n
    max_n = ((1 << 62) - 1) // max(in_stride, out_stride)
    pre = z.And(z.UGT(n, 0), z.ULE(n, max_n))
    # Runtime disjointness guard: no wrap + (dst + out_bytes <= src OR src + in_bytes <= dst [OR dst == src])
    no_wrap = z.And(z.UGE(dst + out_bytes, dst), z.UGE(src + in_bytes, src))
    disjoint = z.Or(z.ULE(dst + out_bytes, src), z.ULE(src + in_bytes, dst))
    guard = z.And(no_wrap, z.Or(disjoint, dst == src) if allow_equal else disjoint)

    bounds = _offset_bounds()
    # Apply offset_bounds to each non-wrapping span. If two legal offsets
    # alias then a single address must lie in both half-open intervals.
    addr = z.BitVec("addr", 64)
    overlap = z.And(z.ULE(dst, addr), z.ULT(addr, dst + out_bytes),
                    z.ULE(src, addr), z.ULT(addr, src + in_bytes))
    result = prove(
        z.And(pre, guard, dst != src if allow_equal else True, overlap),
        f"disjoint(in={in_stride},out={out_stride},eq={allow_equal})",
    )
    return dict(result, offset_bounds_sha256=bounds["smt2_sha256"])


# ===========================================================================
# Synthesis & Isolated Subprocess Machine-Code Verification (C5 / S7L Hardened)
# ===========================================================================


@lru_cache(256)
def synth(spec: Union[BitSpec, str]) -> BitKernel:
    return synth_kernel(normalize_spec(spec))


def _worker_verify_entry(spec_json_str: str, code: bytes) -> str:
    """Entry point invoked inside isolated worker subprocess (bounded memory, NEVER unlimited stack!)."""
    # Cap virtual memory at 4 GiB; NEVER touch RLIMIT_STACK!
    mem_cap = 4 * 1024 * 1024 * 1024
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        target = mem_cap if hard == resource.RLIM_INFINITY else min(mem_cap, hard)
        if soft == resource.RLIM_INFINITY or soft > target:
            resource.setrlimit(resource.RLIMIT_AS, (target, hard))
    except (ValueError, OSError):
        pass

    payload = json.loads(spec_json_str)
    spec = spec_from_json_dict(payload["spec"])
    req_feats = tuple(payload["required_features"])
    exec_end = int(payload["code_exec_end"])
    base_k = synth(spec)
    # Verify the EXACT submitted code bytes (not just locally synthesized bytes!)
    meta = dict(base_k.metadata)
    meta["code_exec_end"] = exec_end
    k = replace(
        base_k,
        code_bytes=code,
        code_sha256=digest(code),
        required_features=req_feats,
        metadata=meta,
    )
    res = machine.verify_kernel(k)
    if not res.verified or res.bitwuzla_status != "unsat" or res.z3_status != "unsat":
        raise ValueError(f"machine verification failed: {res}")
    return json.dumps(
        {
            "code_sha256": k.code_sha256,
            "smt2_sha256": res.smt2_sha256,
            "lengths": list(res.lengths_checked),
        }
    )


def _isolated_machine_check(k: BitKernel) -> Tuple[Dict[str, object], bool]:
    """Run Bitwuzla+Z3 decoded machine-code verifier in an isolated worker subprocess."""
    tools_dir = str(Path(__file__).resolve().parents[1])
    spec_payload = json.dumps(
        {
            "spec": spec_to_json_dict(k.spec),
            "required_features": list(k.required_features),
            "code_exec_end": int(k.metadata.get("code_exec_end", len(k.code_bytes))),
        },
        sort_keys=True,
    )
    cmd = [
        sys.executable,
        "-B",
        "-c",
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from pare_x86_bitpack.proof import _worker_verify_entry; "
        "print(_worker_verify_entry(sys.argv[2], sys.stdin.buffer.read()))",
        tools_dir,
        spec_payload,
    ]
    run = subprocess.run(cmd, input=k.code_bytes, capture_output=True)
    retried = run.returncode == -signal.SIGSEGV
    if retried:
        print("warning: BitPack verifier received SIGSEGV, retrying entire proof", file=sys.stderr)
        run = subprocess.run(cmd, input=k.code_bytes, capture_output=True)
    if run.returncode != 0:
        detail = run.stderr.decode(errors="replace").strip()
        raise ValueError(f"BitPack verifier exited {run.returncode}: {detail}")
    out = json.loads(run.stdout.decode())
    if out.get("code_sha256") != k.code_sha256:
        raise ValueError("BitPack verifier returned a different kernel SHA-256")
    return out, retried


# ===========================================================================
# Tamper-Evident Certification Cache & Committed Seals
# ===========================================================================


def _cache_root() -> Path:
    root = Path(os.getenv("PARE_CACHE", "~/.cache/pare")).expanduser() / "bitpack"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _verifier_digest(spec: BitSpec) -> str:
    """Bind the verifier to its semantic input as well as its source."""
    pkg = Path(__file__).resolve().parent
    h = sha256()
    for fname in ("synth.py", "smt_verify.py", "antt_cert.py", "proof.py"):
        h.update((pkg / fname).read_bytes())
    # Distinct feature profiles can emit identical instructions but require
    # separate evidence for their symbols. Never reuse or reject a sibling.
    h.update(json.dumps(spec_to_json_dict(spec), sort_keys=True).encode())
    return h.hexdigest()


def _check_committed_cert(k: BitKernel) -> Optional[Dict[str, object]]:
    """If a committed AnTT seal exists under `certs/`, validate exact bytes & SHA-256."""
    cpath = DEFAULT_CERT_DIR / f"{k.symbol}.antt_cert.json"
    if not cpath.is_file():
        return None
    raw = cpath.read_bytes()
    cert = json.loads(raw)
    if (
        not cert.get("passed")
        or cert.get("axioms") != "none"
        or cert.get("kernel_code_sha256") != k.code_sha256
        or not cert.get("statement_hashes")
    ):
        raise ValueError(f"invalid committed AnTT certificate for {k.symbol}")
    decoded_hex = {k.code_bytes[i.ip : i.next_ip].hex() for i in k.decode_instructions()}
    for lbl, hx in cert.get("certified_instructions", {}).items():
        if hx not in decoded_hex:
            raise ValueError(f"committed cert instruction {lbl}={hx} absent from {k.symbol}")
    return {
        "module": cert["module_name"],
        "certificate_sha256": digest(raw),
        "axioms": "none",
        "statements": cert["statement_hashes"],
        "encodings": cert["certified_instructions"],
    }


def certify(
    spec: Union[BitSpec, str],
    *,
    force_cold: bool = False,
    cert_dir: Optional[Path] = None,
) -> Dict[str, object]:
    """Fail-closed kernel certification with `fcntl`-locked tamper-evident disk cache.

    Cold miss:
      1. Runs Anthropic `x86-model/x86/antt` (`antt` + `antt-core --allow-native-ext nat --hashes`,
         `axioms: none`, `0` holes) on all unique AVX2/BMI2/GFNI instructions + kernel semantics.
      2. Runs isolated dual-solver `Bitwuzla + Z3` decoded machine-code verification (`smt_verify.py`)
         with unaligned bases, symbolic GPRs/YMMs, exact operand widths, and `vzeroupper` check.
      3. Persists tamper-evident cache entry keyed by `(code_sha256, verifier_sha256)`.
    """
    s = normalize_spec(spec)
    k = synth(s)
    if digest(k.code_bytes) != k.code_sha256:
        raise ValueError("kernel code SHA-256 mismatch")

    root = _cache_root()
    verifier = _verifier_digest(s)
    path = root / f"{k.code_sha256}-{verifier}.json"
    lock_path = path.with_suffix(".lock")
    retried = False

    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not force_cold and cert_dir is None and path.exists():
            cached = json.loads(path.read_bytes())
            checksum = cached.pop("proof_sha256", None) if isinstance(cached, dict) else None
            if (
                checksum == digest(json.dumps(cached, sort_keys=True).encode())
                and cached.get("symbol") == k.symbol
                and cached.get("spec") == json.loads(json.dumps(spec_to_json_dict(s)))
                and cached.get("required_features") == list(k.required_features)
                and cached.get("abi") == s.abi_sig
                and cached.get("size") == len(k.code_bytes)
                and cached.get("strategy") == k.strategy
                and cached.get("family") == k.family
                and cached.get("sha256") == k.code_sha256
                and cached.get("verifier_sha256") == verifier
                and cached.get("decoded_lengths") == list(machine.default_verify_lengths(s))
                and cached.get("machine") == {"bitwuzla": "unsat", "z3": "unsat"}
                and cached.get("antt", {}).get("axioms") == "none"
            ):
                return dict(cached, cache_hit=True)
            raise ValueError("invalid BitPack proof cache entry")

        # Cold certification: run AnTT (under exclusive lock) + isolated Bitwuzla/Z3 SMT
        antt_lock = root / "antt.lock"
        with antt_lock.open("a") as alock:
            fcntl.flock(alock, fcntl.LOCK_EX)
            antt_res = certify_kernel_antt(
                k,
                cache_dir=root / "antt_model",
                cert_dir=cert_dir,
            )

        smt_out, retried = _isolated_machine_check(k)
        antt_info = {
            "module": antt_res.module_name,
            "axioms": antt_res.axioms,
            "declarations_admitted": antt_res.declarations_admitted,
            "statements": antt_res.statement_hashes,
            "encodings": antt_res.certified_instructions,
            "negative_feature_proofs": list(antt_res.negative_feature_proofs),
            "semantic_proofs": list(antt_res.semantic_proofs),
        }
        info: Dict[str, object] = {
            "symbol": k.symbol,
            "abi": s.abi_sig,
            "sha256": k.code_sha256,
            "size": len(k.code_bytes),
            "family": k.family,
            "strategy": k.strategy,
            "required_features": list(k.required_features),
            "antt": antt_info,
            "verifier_sha256": verifier,
            "machine": {"bitwuzla": "unsat", "z3": "unsat"},
            "smt2_sha256": smt_out["smt2_sha256"],
            "decoded_lengths": smt_out["lengths"],
            "spec": spec_to_json_dict(s),
        }
        checksum = digest(json.dumps(info, sort_keys=True).encode())
        payload = json.dumps(dict(info, proof_sha256=checksum), sort_keys=True).encode()
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as tmp:
            tmp.write(payload)
        os.replace(tmp.name, path)

    if retried:
        info["worker_retry"] = "SIGSEGV"
    return dict(info, cache_hit=False)


# ===========================================================================
# Hidden Weak COMDAT Object Embedding & Post-Link ELF Audit
# ===========================================================================


def embed(
    kernels: Mapping[str, Union[BitKernel, BitSpec, str]],
    path: Union[str, Path],
) -> Path:
    """Compile hidden 32-byte-aligned weak COMDAT `.o` object and verify exact bytes & SHA-256."""
    out_path = Path(path)
    resolved: Dict[str, BitKernel] = {}
    for sym, item in sorted(kernels.items()):
        k = item if isinstance(item, BitKernel) else synth(item)
        if k.symbol != sym:
            raise ValueError(f"embed symbol mismatch: key={sym!r} vs kernel={k.symbol!r}")
        if digest(k.code_bytes) != k.code_sha256:
            raise ValueError(f"kernel SHA-256 mismatch before embed for {sym!r}")
        resolved[sym] = k

    lines = ['.section .note.GNU-stack,"",@progbits']
    for sym, k in sorted(resolved.items()):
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
        ["as", "--64", "-o", str(out_path)],
        input=("\n".join(lines) + "\n").encode(),
        check=True,
    )
    with tempfile.TemporaryDirectory() as td:
        bin_path = Path(td) / "sec.bin"
        for sym, k in resolved.items():
            subprocess.run(
                ["objcopy", "-O", "binary", "-j", ".text." + sym, str(out_path), str(bin_path)],
                check=True,
            )
            raw = bin_path.read_bytes()
            if raw != k.code_bytes or digest(raw) != k.code_sha256:
                raise ValueError(f"embedded leaf bytes mismatch for {sym!r}")
    return out_path


def linked(binary: Union[str, Path]) -> Iterator[Dict[str, object]]:
    """Audit every `__pare_bp_*` symbol in a linked ELF binary against certified machine code."""
    tools_dir = str(Path(__file__).resolve().parents[1])
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import kernel as elf_kernel

    bin_path = Path(binary)
    names = subprocess.check_output(["nm", "-S", "--defined-only", str(bin_path)], text=True)
    data = bin_path.read_bytes()
    for line in names.splitlines():
        fields = line.split()
        if len(fields) != 4 or not fields[-1].startswith("__pare_bp_"):
            continue
        sym = fields[-1]
        sym_size = int(fields[1], 16)
        code = elf_kernel.extract(data, sym.encode(), sym_size).code
        spec = spec_from_symbol(sym, code_bytes=code)
        k = synth(spec)
        if k.symbol != sym or code != k.code_bytes or digest(code) != k.code_sha256:
            raise ValueError(f"unexpected linked bitpack kernel bytes for {sym!r}")
        info = certify(spec)
        yield dict(
            symbol=sym,
            cert_key=sym,
            bytes_len=len(code),
            bytes_sha256=k.code_sha256,
            proof=info,
        )

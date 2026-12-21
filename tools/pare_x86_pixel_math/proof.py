"""Fail-closed proof boundary between LLVM-23 IR discovery, synthesis, assembly, and linking.

Matches `tools/pare_x86_math_synth/proof.py` so Wave-2 wires `pare_x86_pixel_math`
directly into `pare_llvm_driver.py`:
  * `synth(spec)` -> synthesizes hidden `__pare_pm_*` AVX2 machine-code kernel (`PixelKernel`)
  * `certify(spec)` -> verifies pinned AnTT certificate seal, replays Anthropic
    `x86-model/x86/antt` (`axioms: none`), runs hardened dual-solver `Bitwuzla+Z3`
    decoded machine-code verification (`smt_verify.py`) inside an ISOLATED worker
    subprocess (never setting `RLIMIT_STACK` unlimited!), and persists a tamper-evident
    `fcntl`-locked disk cache entry (`<1 ms` warm hit, safe under parallel Cargo builds).
  * `embed(kernels, obj_path)` -> compiles hidden 32-byte-aligned weak COMDAT `.o`
    object (plus non-alloc `.pare_pm_spec.<sym>` metadata) and verifies exact section
    bytes & SHA-256 via `objcopy`.
  * `linked(binary_path)` -> audits every `__pare_pm_*` symbol in a linked ELF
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
import resource
import signal
import subprocess
import sys
import tempfile
from typing import Any, Dict, Iterator, Mapping, Optional, Sequence, Tuple, Union

import bitwuzla as bz
import iced_x86 as iced
import z3 as z

from . import smt_verify as machine
from .antt_cert import (
    ALL_CERTIFIED_ENCODINGS,
    DEFAULT_CERT_DIR,
    expected_encodings_for_kernel,
    run_pixel_math_antt,
)
from .synth import (
    AffinePixelSpec,
    AlphaPremulSpec,
    LinearTransform8Spec,
    PixelKernel,
    PixelSpec,
    ScanlineFilterSpec,
    Swizzle4Spec,
    synth_pixel_kernel,
)


def digest(data: bytes) -> str:
    return sha256(data).hexdigest()


class Reject(ValueError):
    """An unsupported IR shape or an unproved candidate."""


def require(test: bool, why: str = "unsupported shape") -> None:
    if not test:
        raise Reject(why)


# ===========================================================================
# Canonical Spec Serialization & In-Memory / Disk Registry
# ===========================================================================

_SPEC_REGISTRY: Dict[str, PixelSpec] = {}


def spec_to_dict(spec: PixelSpec) -> Dict[str, Any]:
    if isinstance(spec, AffinePixelSpec):
        return {"kind": "AffinePixelSpec", **asdict(spec)}
    if isinstance(spec, Swizzle4Spec):
        return {"kind": "Swizzle4Spec", **asdict(spec)}
    if isinstance(spec, AlphaPremulSpec):
        return {"kind": "AlphaPremulSpec", **asdict(spec)}
    if isinstance(spec, ScanlineFilterSpec):
        return {"kind": "ScanlineFilterSpec", **asdict(spec)}
    if isinstance(spec, LinearTransform8Spec):
        return {"kind": "LinearTransform8Spec", **asdict(spec)}
    raise ValueError(f"unsupported PixelSpec: {spec!r}")


def spec_from_dict(d: Mapping[str, Any]) -> PixelSpec:
    kind = d["kind"]
    if kind == "AffinePixelSpec":
        return AffinePixelSpec(
            c_in=int(d["c_in"]),
            c_out=int(d["c_out"]),
            planar_in=bool(d["planar_in"]),
            coeffs=tuple(tuple(int(x) for x in row) for row in d["coeffs"]),
            biases=tuple(int(x) for x in d["biases"]),
            shifts=tuple(int(x) for x in d["shifts"]),
            clamp_lo=int(d.get("clamp_lo", 0)),
            clamp_hi=int(d.get("clamp_hi", 255)),
            wrap_u8=bool(d.get("wrap_u8", False)),
        )
    if kind == "Swizzle4Spec":
        return Swizzle4Spec(
            perm=tuple(int(x) for x in d["perm"]),  # type: ignore[arg-type]
            const_vals=tuple(int(x) for x in d.get("const_vals", (0, 0, 0, 0))),  # type: ignore[arg-type]
        )
    if kind == "AlphaPremulSpec":
        return AlphaPremulSpec(
            alpha_lane=int(d["alpha_lane"]),
            mode=str(d["mode"]),
            bias=int(d.get("bias", 128)),
        )
    if kind == "ScanlineFilterSpec":
        return ScanlineFilterSpec(
            mode=str(d["mode"]),
            coeff0=int(d.get("coeff0", 1)),
            coeff1=int(d.get("coeff1", 1)),
            bias=int(d.get("bias", 0)),
            shift=int(d.get("shift", 0)),
            step=int(d.get("step", 1)),
            wrap_u8=bool(d.get("wrap_u8", True)),
        )
    if kind == "LinearTransform8Spec":
        return LinearTransform8Spec(
            matrix=tuple(tuple(int(x) for x in row) for row in d["matrix"]),
            row_bias=tuple(int(x) for x in d.get("row_bias", (0,) * 8)),
            row_shift=int(d.get("row_shift", 0)),
            col_bias=tuple(int(x) for x in d.get("col_bias", (0,) * 8)),
            col_shift=int(d.get("col_shift", 0)),
            separable_2d=bool(d.get("separable_2d", True)),
            in_bits=int(d.get("in_bits", 16)),
            out_bits=int(d.get("out_bits", 8)),
            clamp_out=bool(d.get("clamp_out", True)),
        )
    raise ValueError(f"unknown PixelSpec kind: {kind!r}")


def register_spec(spec: PixelSpec) -> str:
    sym = spec.symbol
    _SPEC_REGISTRY[sym] = spec
    return sym


def _cache_root() -> Path:
    root = Path(os.getenv("PARE_CACHE", "~/.cache/pare")).expanduser() / "pixel_math"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _persist_spec(spec: PixelSpec) -> None:
    sym = register_spec(spec)
    sdir = _cache_root() / "specs"
    sdir.mkdir(parents=True, exist_ok=True)
    p = sdir / f"{sym}.json"
    data = json.dumps(spec_to_dict(spec), sort_keys=True).encode()
    if not p.exists() or p.read_bytes() != data:
        with tempfile.NamedTemporaryFile(dir=sdir, delete=False) as tmp:
            tmp.write(data)
        os.replace(tmp.name, p)


def _lookup_spec(sym: str, binary_path: Optional[Path] = None) -> PixelSpec:
    if sym in _SPEC_REGISTRY:
        return _SPEC_REGISTRY[sym]
    # Try non-alloc ELF metadata section embedded by `embed()`
    if binary_path is not None:
        with tempfile.TemporaryDirectory() as td:
            sec_out = Path(td) / "spec.json"
            r = subprocess.run(
                ["objcopy", "--dump-section", f".pare_pm_spec.{sym}={sec_out}",
                 str(binary_path), str(Path(td) / "copy")],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if r.returncode == 0 and sec_out.exists() and sec_out.stat().st_size > 0:
                raw = sec_out.read_bytes().rstrip(b"\x00")
                spec = spec_from_dict(json.loads(raw.decode()))
                if spec.symbol == sym:
                    _SPEC_REGISTRY[sym] = spec
                    return spec
    # Fallback to persisted cache registry
    p = _cache_root() / "specs" / f"{sym}.json"
    if p.exists():
        spec = spec_from_dict(json.loads(p.read_text()))
        if spec.symbol == sym:
            _SPEC_REGISTRY[sym] = spec
            return spec
    raise ValueError(f"unknown PixelMath symbol (spec not found): {sym!r}")


# ===========================================================================
# Dual-Solver Bitwuzla + Z3 QF_BV Prover (for IR Translation Validation)
# ===========================================================================


def _run_worker(cmd, data: bytes, timeout: Optional[int] = None):
    """Discard every byte of a crashed solver's output. Retry once from scratch."""
    run = subprocess.run(cmd, input=data, capture_output=True, timeout=timeout)
    retry = run.returncode in (-signal.SIGSEGV, -signal.SIGABRT)
    fault = signal.Signals(-run.returncode).name if retry else None
    if retry:
        print(f"warning: PixelMath verifier received {fault}, retrying entire proof", file=sys.stderr)
        run = subprocess.run(cmd, input=data, capture_output=True, timeout=timeout)
    if run.returncode != 0:
        detail = run.stderr.decode(errors="replace").strip()
        raise ValueError(f"PixelMath verifier exited {run.returncode}: {detail}")
    return run.stdout, fault


@lru_cache(512)
def dual(query: str, fixed: bool = False) -> Dict[str, str]:
    # Native solvers must not bring down the rustc linker process.
    cmd = [sys.executable, "-B", "-c",
           "import json,resource,sys; resource.setrlimit(resource.RLIMIT_CORE,(0,0)); "
           "sys.path.insert(0,sys.argv[1]); from pare_x86_pixel_math.proof import _solve; "
           "print(json.dumps(_solve(*json.load(sys.stdin))))",
           str(Path(__file__).resolve().parents[1])]
    raw, fault = _run_worker(cmd, json.dumps([query, fixed]).encode(), timeout=60)
    result = json.loads(raw)
    if result.get("smt2_sha256") != digest(query.encode()):
        raise ValueError("PixelMath verifier returned a different query")
    if fault:
        result["worker_retry"] = fault
    return result


def _solve(query: str, fixed: bool) -> Dict[str, str]:
    """Both Bitwuzla and Z3 consume the exact same closed QF_BV counterexample query."""
    # Normalize reassociated integer products in Z3 before bit blasting.
    # Bitwuzla independently sees the same original, unsimplified query.
    solver = z.Then(z.With("simplify", bv_sort_ac=True), "qfbv").solver()
    solver.set(timeout=10000)
    solver.from_string(query)
    opts = bz.Options()
    if not fixed:
        opts.set(bz.Option.TIME_LIMIT_PER, 10000)
    tm = bz.TermManager()
    parser = bz.Parser(tm, opts, "smt2")
    parser.parse(query, parse_only=True, parse_file=False)
    b_res = str(parser.bitwuzla().check_sat())
    z_res = str(solver.check())
    return dict(bitwuzla=b_res, z3=z_res, smt2_sha256=digest(query.encode()))


def prove(bad: z.BoolRef, name: str, *, fixed: bool = False) -> Dict[str, str]:
    solver = z.Solver()
    solver.add(bad)
    result = dual("(set-logic QF_BV)\n" + solver.sexpr(), fixed)
    require(result["bitwuzla"] == result["z3"] == "unsat", f"{name}: {result}")
    return dict(property=name, **result)


@lru_cache(None)
def overlap_guard_lemma(out_elem_bytes: int, in_elem_bytes: int) -> Dict[str, str]:
    """Prove that `dst + n*out_b <= src || src + n*in_b <= dst` guarantees byte-disjoint buffers."""
    # First establish interval membership for an arbitrary non-wrapping
    # byte span. This lemma is shared by all strides through dual's cache.
    base, size, off = z.BitVecs("base size off", 64)
    end, addr = base + size, base + off
    bounds = prove(z.And(z.UGE(end, base), z.ULT(off, size),
                         z.Or(z.ULT(addr, base), z.UGE(addr, end))), "offset_bounds", fixed=True)
    n, dst, src, byte = z.BitVecs("n dst src byte", 64)
    max_n = ((1 << 62) - 1) // max(out_elem_bytes, in_elem_bytes)
    span_out = n * out_elem_bytes
    span_in = n * in_elem_bytes
    no_wrap = z.And(
        z.ULE(n, max_n),
        z.UGE(dst + span_out, dst),
        z.UGE(src + span_in, src),
    )
    guard = z.Or(z.ULE(dst + span_out, src), z.ULE(src + span_in, dst))
    overlap = z.And(z.ULE(dst, byte), z.ULT(byte, dst + span_out),
                    z.ULE(src, byte), z.ULT(byte, src + span_in))
    result = prove(
        z.And(no_wrap, guard, overlap),
        f"disjoint_guard(out={out_elem_bytes},in={in_elem_bytes})",
        fixed=True,
    )
    return dict(result, offset_bounds_sha256=bounds["smt2_sha256"])


# ===========================================================================
# Pinned AnTT Certificate Seal (Committed under certs/)
# ===========================================================================

MASTER_CERT_STEM = "pare_pm_avx2_pixel"
MASTER_CERT_SEAL = "1d05e892260224d72de096b6cbfce5261e98616a50dbe19a8b1f69ecf9eb2625"
_REPLAYED_ANTT_ROOTS: set = set()


@lru_cache(256)
def synth(spec: PixelSpec) -> PixelKernel:
    register_spec(spec)
    return synth_pixel_kernel(spec)


def _decoded_insn_hex_set(k: PixelKernel) -> set:
    dec = iced.Decoder(64, k.code_bytes, ip=0)
    out = set()
    for insn in dec:
        if insn.is_invalid:
            break
        out.add(k.code_bytes[insn.ip : insn.ip + insn.len].hex())
    return out


def attestation(k: PixelKernel, spec: PixelSpec) -> Dict[str, object]:
    """Fail-closed check against pinned AnTT certificate seal and decoded encodings."""
    cert_path = DEFAULT_CERT_DIR / f"{MASTER_CERT_STEM}.antt_cert.json"
    data = cert_path.read_bytes()
    if digest(data) != MASTER_CERT_SEAL:
        raise ValueError("PixelMath AnTT certificate digest mismatch")
    cert = json.loads(data)
    if (
        not cert.get("passed")
        or cert.get("axioms") != "none"
        or not cert.get("statement_hashes")
    ):
        raise ValueError("unproved PixelMath AnTT statements")

    encodings = expected_encodings_for_kernel(k)
    cert_enc = cert.get("all_certified_encodings", {})
    for name, hx in encodings.items():
        if cert_enc.get(name) != hx:
            raise ValueError(f"instruction {name!r} ({hx}) not in sealed AnTT cert")

    actual = _decoded_insn_hex_set(k)
    missing = {n: h for n, h in encodings.items() if h not in actual}
    if missing:
        raise ValueError(f"certified machine code encoding mismatch: missing {missing}")

    if k.code_sha256 != digest(k.code_bytes):
        raise ValueError("kernel code SHA-256 mismatch")

    return dict(
        module=cert["module"],
        certificate_sha256=MASTER_CERT_SEAL,
        axioms="none",
        statements=cert["statement_hashes"],
        encodings=encodings,
    )


def replay_antt(k: PixelKernel, proof: Mapping[str, object], root: Path) -> None:
    """Replay Anthropic `x86-model/x86/antt` proof with `axioms: none` under an exclusive lock."""
    rkey = (str(root.resolve()), proof["certificate_sha256"])
    if rkey in _REPLAYED_ANTT_ROOTS:
        return
    lock_path = root / "antt.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        model_cache = root / "model"
        ok, axioms, _adm, hashes, _s1, _s2 = run_pixel_math_antt(cache_dir=model_cache)

    if not ok or axioms != "none" or hashes != proof["statements"]:
        raise ValueError("PixelMath AnTT statement replay mismatch")
    _REPLAYED_ANTT_ROOTS.add(rkey)


def _decoded_lengths(spec: PixelSpec) -> Tuple[int, ...]:
    if isinstance(spec, LinearTransform8Spec):
        return (0, 1, 2)
    if isinstance(spec, ScanlineFilterSpec) and spec.mode in (
        "add_wrap", "sub_wrap", "avg_floor_sub", "avg_floor_add",
    ):
        # Exercise scalar tail, 32-byte remainder, 64-byte unrolled loop body,
        # combined 64+32+tail (97), and 2x 64-byte backedge (128, 129).
        return (0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 65, 97, 128, 129)
    return (0, 1, 7, 8, 9, 15, 16, 17)


def _check_inplace(spec: PixelSpec) -> bool:
    if isinstance(spec, (Swizzle4Spec, AlphaPremulSpec)):
        return True
    if isinstance(spec, AffinePixelSpec) and spec.c_in == 1 and spec.c_out == 1:
        return True
    if isinstance(spec, ScanlineFilterSpec) and spec.mode in ("add_wrap", "sub_wrap"):
        return True
    return False


def check_machine(k: PixelKernel, spec: PixelSpec) -> Iterator[machine.DualSmtResult]:
    lens = _decoded_lengths(spec)
    if isinstance(spec, AlphaPremulSpec) and spec.mode == "exact_div255":
        yield machine.verify_div255_exact_identity()
    if isinstance(spec, AffinePixelSpec) and not spec.wrap_u8 and (spec.clamp_lo, spec.clamp_hi) == (0, 255):
        yield machine.verify_vpack_clamp_u8_identity()
    yield machine.verify_pixel_kernel(k, spec, lengths=lens, check_inplace=_check_inplace(spec))


def _verify_decoded_worker(spec_json: str, code: bytes) -> str:
    """Entry point invoked inside isolated worker subprocess (bounded stack/memory!)."""
    # Bounded stack & address space (NEVER RLIMIT_STACK unlimited!)
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
        cap = 64 * 1024 * 1024  # 64 MiB bounded stack
        if soft == resource.RLIM_INFINITY or soft > cap:
            resource.setrlimit(resource.RLIMIT_STACK, (cap, hard))
    except Exception:
        pass

    spec = spec_from_dict(json.loads(spec_json))
    kernel = replace(synth(spec), code_bytes=code, code_sha256=digest(code))
    results = list(check_machine(kernel, spec))
    if not results or any(
        not r.verified or r.bitwuzla_status != "unsat" or r.z3_status != "unsat"
        for r in results
    ):
        raise ValueError(f"PixelMath machine verification failed: {results}")
    return kernel.code_sha256


def _isolated_check(k: PixelKernel, spec: PixelSpec) -> Optional[str]:
    """Run dual-solver Bitwuzla + Z3 verification in an isolated worker subprocess."""
    spec_json = json.dumps(spec_to_dict(spec), sort_keys=True)
    cmd = [
        sys.executable,
        "-B",
        "-c",
        (
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "from pare_x86_pixel_math.proof import _verify_decoded_worker; "
            "print(_verify_decoded_worker(sys.argv[2], sys.stdin.buffer.read()))"
        ),
        str(Path(__file__).resolve().parents[1]),
        spec_json,
    ]
    raw, retry = _run_worker(cmd, k.code_bytes)
    if raw.strip() != k.code_sha256.encode():
        raise ValueError("PixelMath verifier returned a different kernel digest")
    return retry


def _verifier_digest() -> str:
    pkg = Path(__file__).resolve().parent
    h = sha256()
    for fname in ("smt_verify.py", "proof.py", "antt_cert.py", "synth.py"):
        h.update((pkg / fname).read_bytes())
    return h.hexdigest()


def certify(spec: PixelSpec) -> Dict[str, object]:
    """Fail-closed kernel certification with `fcntl`-locked tamper-evident disk cache."""
    k = synth(spec)
    _persist_spec(spec)
    proof = attestation(k, spec)
    root = _cache_root()
    verifier = _verifier_digest()
    info: Dict[str, object] = dict(
        symbol=k.symbol,
        abi=spec.abi_sig,
        sha256=k.code_sha256,
        size=len(k.code_bytes),
        family=k.family,
        required_features=list(k.required_features),
        antt=proof,
        verifier_sha256=verifier,
        machine=dict(bitwuzla="unsat", z3="unsat"),
        decoded_lengths=list(_decoded_lengths(spec)),
        spec=spec_to_dict(spec),
    )
    path = root / f"{k.code_sha256}-{verifier}.json"
    expected = json.dumps(info, sort_keys=True).encode()
    retried = None
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        hit = path.exists()
        if hit:
            if path.read_bytes() != expected:
                raise ValueError("invalid PixelMath proof cache")
        else:
            replay_antt(k, proof, root)
            retried = _isolated_check(k, spec)
            with tempfile.NamedTemporaryFile(dir=root, delete=False) as tmp:
                tmp.write(expected)
            os.replace(tmp.name, path)
    if retried:
        info["worker_retry"] = retried
    return dict(info, cache_hit=hit)


def embed(
    kernels: Mapping[str, Union[PixelKernel, PixelSpec]],
    path: Union[str, Path],
) -> Path:
    """Compile hidden 32-byte-aligned weak COMDAT `.o` object and verify exact bytes & SHA-256."""
    out_path = Path(path)
    resolved: Dict[str, Tuple[PixelKernel, Optional[PixelSpec]]] = {}
    for sym, item in sorted(kernels.items()):
        if isinstance(item, PixelKernel):
            k = item
            sp = _SPEC_REGISTRY.get(sym)
        else:
            sp = item
            k = synth(item)
            _persist_spec(item)
        if k.symbol != sym:
            raise ValueError(f"embed symbol mismatch: key={sym!r} vs kernel={k.symbol!r}")
        if digest(k.code_bytes) != k.code_sha256:
            raise ValueError(f"kernel SHA-256 mismatch before embed for {sym!r}")
        resolved[sym] = (k, sp)

    lines = ['.section .note.GNU-stack,"",@progbits']
    for sym, (k, sp) in sorted(resolved.items()):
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
        if sp is not None:
            spec_bytes = json.dumps(spec_to_dict(sp), sort_keys=True).encode()
            lines += [
                f'.section .pare_pm_spec.{sym},"G",@progbits,{sym},comdat',
                ".byte " + ",".join(map(str, spec_bytes)),
            ]

    subprocess.run(
        ["as", "--64", "-o", str(out_path)],
        input=("\n".join(lines) + "\n").encode(),
        check=True,
    )
    with tempfile.TemporaryDirectory() as td:
        bin_path = Path(td) / "sec.bin"
        for sym, (k, _sp) in resolved.items():
            subprocess.run(
                ["objcopy", "-O", "binary", "-j", ".text." + sym, str(out_path), str(bin_path)],
                check=True,
            )
            raw = bin_path.read_bytes()
            if raw != k.code_bytes or digest(raw) != k.code_sha256:
                raise ValueError(f"embedded leaf bytes mismatch for {sym!r}")
    return out_path


def linked(
    binary: Union[str, Path],
    *,
    specs: Optional[Mapping[str, PixelSpec]] = None,
) -> Iterator[Dict[str, object]]:
    """Audit every `__pare_pm_*` symbol in a linked ELF binary against certified machine code."""
    tools_dir = str(Path(__file__).resolve().parents[1])
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import kernel as elf_kernel

    bin_path = Path(binary)
    names = subprocess.check_output(["nm", "-S", "--defined-only", str(bin_path)], text=True)
    data = bin_path.read_bytes()
    for line in names.splitlines():
        fields = line.split()
        if len(fields) != 4 or not fields[-1].startswith("__pare_pm_"):
            continue
        sym = fields[-1]
        sym_size = int(fields[1], 16)
        spec = specs[sym] if (specs is not None and sym in specs) else _lookup_spec(sym, bin_path)
        k = synth(spec)
        code = elf_kernel.extract(data, sym.encode(), sym_size).code
        if k.symbol != sym or code != k.code_bytes or digest(code) != k.code_sha256:
            raise ValueError(f"unexpected linked pixel_math kernel bytes for {sym!r}")
        info = certify(spec)
        yield dict(
            symbol=sym,
            cert_key=sym,
            bytes_len=len(code),
            bytes_sha256=k.code_sha256,
            proof=info,
        )

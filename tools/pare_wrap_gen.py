#!/usr/bin/env python3
"""Linux x86-64 Pare link adapter. Invoked only for candidate rustc commands."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter_ns

import kernel
import pare_auto

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "certs/pare_certs.json"
ASCII = "bytes:find_first_non_ascii"
HAM = "bytes:hamming_u8"
SCAN = "scan:prefix_add_u8_s"
REV = "lut:iupac_revcomp_u8"
# Source identity is a semantic prerequisite. A symbol suffix and a matching
# register count alone are insufficient authorization to replace a function.
PINS = {
    "bstr": {
        "ascii.rs": "5017f012c9f923a69c41582b0a890f11406619c07d5fe65cd2ecae9c49a49ba6",
        "utf8.rs": "2b40260ce316c466b223616fa27210e93d01b18bcb2f7838b88f5e2b759afef5",
    },
    "png": {
        "filter/mod.rs": "d5192fc8b6587397961abbf74812c4104efdd9f6f87987816afa0f5f5de3b406",
        "common.rs": "ee21d9ec90dc64394b6d9656c14543535a6dbe5e9528c91e4e1648299b2731c8",
        "benchable_apis.rs": "be9c486ebaaa698517b7c0ac5c4d9ecf812eee4e6454bd32dfcb790048b3a0f9",
    },
    "bio": {
        "alignment/distance.rs": "a466d20094dcc5aacc8beeb7251d92dac18104330c77984e6a20929da40e201f",
        "alphabets/dna.rs": "f53da54437d11a2938df84430799046c7edf744909f05cdc5801f0a92b36f739",
    },
}
# (owner, v0 suffix, LLVM return, argument registers, certificate keys)
ADAPTERS = {
    "ascii": ("bstr", "4bstr5ascii20first_non_ascii_byte", "i64", "ptr i64", [ASCII]),
    "validate": ("bstr", "4bstr4utf88validate", "void", "ptr ptr i64", [ASCII]),
    "hamming": ("bio", "3bio9alignment8distance7hamming", "i64", "ptr i64 ptr i64", [HAM]),
    "simd_hamming": ("bio", "3bio9alignment8distance4simd7hamming", "i64", "ptr i64 ptr i64", [HAM]),
    "png_sub": (
        "png",
        "3png14benchable_apis8unfilter",
        "void",
        "i8 i8 ptr i64 ptr i64",
        [SCAN + str(i) for i in range(1, 5)],
    ),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def certificates(path=STORE):
    store = json.loads(path.read_bytes())
    if store["schema_version"] != "pare.certs.v1" or store["axioms"] != []:
        raise ValueError("invalid certificate store or nonempty axioms")
    certs = {}
    for item in store["certificates"]:
        key = item["cert_key"]
        code = bytes.fromhex(item["bytes_hex"])
        if (
            key in certs
            or item["axioms"] != []
            or not code
            or len(code) != item["bytes_len"]
            or digest(code) != item["bytes_sha256"]
            or not all(
                re.fullmatch("[0-9a-f]{64}", item[k])
                for k in ("antt_sha256", "antt_core_sha256", "bridge_sha256")
            )
        ):
            raise ValueError(f"invalid certificate {key}")
        certs[key] = item
    if not certs or len(certs) != store["count"]:
        raise ValueError("certificate count mismatch")
    return certs


def signature(cert):
    key = cert["cert_key"]
    args, _, result = cert["abi_sig"].partition(" -> ")
    types = [arg.split(": ", 1)[1] for arg in args.split(", ")]
    inputs = pare_auto.INPUTS[key]
    outputs = ["usize", "u64"] if key.startswith("bytes:") else ["", "()"]
    if types != inputs or result not in outputs:
        raise ValueError(f"unsupported certificate ABI for {key}")
    return ", ".join(f"a{i}: {t}" for i, t in enumerate(types)), result or "()"


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    os.replace(tmp.name, path)


def save(path, data):
    atomic(path, (json.dumps(data, indent=2, sort_keys=True) + "\n").encode())


def matches_sources(src, pins):
    return all((src / p).is_file() and digest((src / p).read_bytes()) == h for p, h in pins.items())


def discover(crate, src, ir, certs, threshold=256):
    """Conservative IR recognizer for the audited source versions."""
    if b'target triple = "x86_64-unknown-linux-gnu"' not in ir[:4096]:
        return []
    pins = PINS[crate]
    if not matches_sources(src, pins):
        return []
    entries = []
    for line in ir.splitlines():
        if not line.startswith(b"define ") or b"@" not in line:
            continue
        prefix, func = line.split(b"@", 1)
        symbol, _, body = func.partition(b"(")
        if not symbol.startswith(b"_R") or re.search(rb"\b(internal|private|\w+cc)\b", prefix):
            continue
        for adapter, (owner, suffix, ret, args, keys) in ADAPTERS.items():
            # The existing hand-vectorized API is an independent comparator.
            # Replacing it regressed short inputs in development measurements.
            if adapter == "simd_hamming" and os.getenv("PARE_REPLACE_SIMD") != "1":
                continue
            if crate != owner or not symbol.endswith(suffix.encode()):
                continue
            # Strip parenthesized parameter attributes (range, captures, sret).
            params = re.sub(rb"\([^()]*\)", b"", body.split(b") unnamed_addr")[0])
            actual = [a.strip().split()[0].decode() for a in params.split(b",")]
            if prefix.split()[-1].decode() != ret or actual != args.split():
                continue
            if adapter == "validate" and b"sret([24 x i8])" not in body:
                continue
            if adapter == "png_sub" and b"range(i8 0, 7)" not in body:
                continue
            available = [k for k in keys if k in certs]
            if available:
                entries.append(
                    {
                        "adapter": adapter,
                        "symbol": symbol.decode(),
                        "threshold": threshold,
                        "certificates": {k: certs[k]["bytes_sha256"] for k in available},
                    }
                )
    return entries


def check_entries(entries, certs):
    seen = set()
    for e in entries:
        sym = e["symbol"]
        if e["adapter"] == "auto":
            key = pare_auto.validate(e)
            if sym in seen or certs[key]["bytes_sha256"] != e["certificates"][key]:
                raise ValueError(f"invalid or duplicate wrap entry for {sym}")
            seen.add(sym)
            signature(certs[key])
            continue
        _, suffix, _, _, keys = ADAPTERS[e["adapter"]]
        if (
            not re.fullmatch(r"_R[A-Za-z0-9_]+", sym)
            or not sym.endswith(suffix)
            or sym in seen
            or type(e.get("short", False)) is not bool
            or type(e["threshold"]) is not int
            or not (32 if e["adapter"] in ("ascii", "validate") else 128) <= e["threshold"] < 2**63
            or not e["certificates"]
        ):
            raise ValueError(f"invalid or duplicate wrap entry for {sym}")
        seen.add(sym)
        for k, h in e["certificates"].items():
            if k not in keys or certs[k]["bytes_sha256"] != h:
                raise ValueError(f"plan and certificate disagree for {sym}")
            signature(certs[k])


def leaf_name(key):
    return "__pare_leaf_" + digest(key.encode())[:16]


def leaf(cert):
    name = leaf_name(cert["cert_key"])
    args, ret = signature(cert)
    code = ",".join(map(str, bytes.fromhex(cert["bytes_hex"])))
    return f"""
core::arch::global_asm!(".hidden {name}");
#[unsafe(naked)]
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.pare.{name}")]
pub unsafe extern "C" fn {name}({args}) -> {ret} {{
    core::arch::naked_asm!(".byte {code}");
}}
"""


def ascii_adapter(kind, sym, threshold, i, short, inline):
    # Use the actual Rust return type for validate (sret in rdi). A naked
    # entry keeps the original argument registers intact on the short path.
    if kind == "ascii":
        args, actual, ret, length = "p:*const u8,n:usize", "p,n", "usize", "rsi"
        action = "return scan(p,n);"
        # A zero-length input or an initial high bit determines the result
        # without any scan. Never load through a dangling empty-slice pointer.
        probe = ('"xor eax,eax", "test rsi,rsi", "jnz 3f", "ret", "3:", '
                 '"test byte ptr [rdi],128", "jz 4f", "ret", "4:",')
        done = ""
        entry = "(p:*const u8,n:usize) -> usize"
        empty = ""
    else:
        args, actual, ret, length = "s:&[u8]", "s", "Result<(),bstr::Utf8Error>", "rdx"
        action = "if scan(s.as_ptr(),s.len()) == s.len() { return Ok(()); }"
        probe = '"test rdx,rdx", "jz {ok}", "test byte ptr [rsi],128", "jnz {real}",'
        done = "ok = sym valid_empty,"
        entry = "(out:*mut u8,p:*const u8,n:usize) -> *mut u8"
        empty = "pub unsafe fn valid_empty(_: &[u8]) -> Result<(),bstr::Utf8Error> { Ok(()) }"
    direct = ""
    operand = ""
    if short:
        # One unsigned comparison covers 32 <= n < 128. A native build
        # falls through into a separately named and audited copy of the leaf.
        direct = f'"lea rcx,[{length}-32]", "cmp rcx,96", '
        if kind == "ascii" and inline:
            name = leaf_name(ASCII) + "_short"
            code = ",".join(map(str, bytes.fromhex(inline["bytes_hex"])))
            direct += f"""
                "jae 5f", ".if !{{native}}", "jmp {{large}}", ".endif",
                ".globl {name}", ".hidden {name}", ".type {name},@function",
                "{name}:", ".byte {code}", ".size {name},.-{name}", "5:",
            """
            operand = 'native = const cfg!(all(target_feature="avx2",target_feature="bmi1")) as usize,'
        else:
            direct += '"jb {large}",'
    compare = (
        f'"cmp {length}, {{limit}}"' if threshold < 2**31 else f'"mov r11, {{limit}}","cmp {length}, r11"'
    )
    return f"""
unsafe extern "Rust" {{
    #[link_name = "__real_{sym}"] fn real{i}({args}) -> {ret};
}}
#[unsafe(naked)]
#[unsafe(export_name = "__wrap_{sym}")]
pub unsafe extern "C" fn wrap{i}{entry} {{
    core::arch::naked_asm!(
        {probe}
        {direct}
        {compare}, "jb {{real}}", "jmp {{large}}",
        {done}
        {operand} limit = const {threshold}, large = sym large{i}, real = sym real{i});
}}
{empty}
#[unsafe(export_name = "__pare_large_{sym}")]
pub unsafe fn large{i}({args}) -> {ret} {{
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("bmi1") {{ {action} }}
    real{i}({actual})
}}
"""


def ascii_scan():
    # On unaligned input, the first window covers the prologue. Full-width
    # overlapping windows avoid the leaf's up-to-127-byte scalar remainder.
    # A hit in an overlap would already have been returned by the prior call.
    name = leaf_name(ASCII)
    return f"""
#[inline(always)]
unsafe fn scan(p:*const u8,n:usize) -> usize {{
    if n < 128 {{ return {name}(p,n); }}
    let skip = if n < 2048 {{ 0 }} else {{ (p as usize).wrapping_neg() & 31 }};
    if skip != 0 {{
        let first = {name}(p,128);
        if first != 128 {{ return first; }}
    }}
    let span = (n-skip) & !127;
    let found = {name}(p.add(skip),span);
    if found < span || skip+span == n {{ return skip+found; }}
    n-128 + {name}(p.add(n-128),128)
}}
"""


def adapter(e, i, inline=None):
    kind, sym, threshold = e["adapter"], e["symbol"], e["threshold"]
    if kind == "auto":
        return pare_auto.adapter(e, leaf_name(pare_auto.validate(e)), i)
    # extern Rust preserves the actual sret layout and the unwinding behavior
    # of the original (notably the unequal-length hamming assertion).
    guard = f'n >= {threshold} && std::is_x86_feature_detected!("avx2")'
    if kind in ("ascii", "validate"):
        return ascii_adapter(kind, sym, threshold, i, e.get("short", threshold < 128), inline)
    if kind == "png_sub":
        args = "f:u8, b:u8, p:*const u8, m:usize, q:*mut u8, n:usize"
        actual, ret = "f,b,p,m,q,n", "()"
        guard = f"f == 1 && {guard}"
        # PNG leaves a partial last chunk unchanged for strides > 1.
        fast = "\n".join(
            f"if b == {k[-1]} && n % {k[-1]} == 0 {{ return {leaf_name(k)}(q,n); }}"
            for k in e["certificates"]
        )
    else:
        args = "p:*const u8, n:usize, q:*const u8, m:usize"
        actual, ret = "p,n,q,m", "u64"
        guard = f'n == m && n <= u32::MAX as usize && std::is_x86_feature_detected!("popcnt") && {guard}'
        fast = f"return {leaf_name(HAM)}(p,q,n) as u64;"
    return f"""
unsafe extern "Rust" {{
    #[link_name = "__real_{sym}"] fn real{i}({args}) -> {ret};
}}
#[unsafe(export_name = "__wrap_{sym}")]
pub unsafe fn wrap{i}({args}) -> {ret} {{
    if {guard} {{ {fast} }}
    real{i}({actual})
}}
"""


def options(args, key):
    for i, arg in enumerate(args):
        if arg == key:
            yield args[i + 1]
        elif arg.startswith(key + "="):
            yield arg[len(key) + 1 :]
        elif key in ("-L", "-C") and arg.startswith(key):
            yield arg[len(key) :]


def option(args, key, default=None):
    return next(options(args, key), default)


def externs(args):
    return {v.split("=", 1)[0]: Path(v.split("=", 1)[1]) for v in options(args, "--extern") if "=" in v}


def output(args):
    emits = [e for vals in options(args, "--emit") for e in vals.split(",")]
    explicit = next((e[5:] for e in emits if e.startswith("link=")), option(args, "-o"))
    if explicit:
        return Path(explicit)
    extra = next((v[15:] for v in options(args, "-C") if v.startswith("extra-filename=")), "")
    return Path(option(args, "--out-dir", ".")) / (option(args, "--crate-name") + extra)


def compile_object(rustc, args, cache, entries, certs, extra_keys=()):
    keys = sorted({k for e in entries for k in e["certificates"]} | set(extra_keys))
    source = "".join(leaf(certs[k]) for k in keys)
    if any(e["adapter"] in ("ascii", "validate") for e in entries):
        source += ascii_scan()
    source += "".join(adapter(e, i, certs.get(ASCII)) for i, e in enumerate(entries))
    flags = [
        "--edition=2021",
        "--crate-name=pare_wraps",
        "--crate-type=lib",
        "--emit=obj",
        "-Copt-level=3",
        "-Crelocation-model=pic",
    ]
    for v in options(args, "-C"):
        if v.startswith(("target-cpu=", "target-feature=", "panic=")):
            flags.append("-C" + v)
    if "-Zmin-function-alignment=64" in args:
        flags.append("-Zmin-function-alignment=64")
    deps = b""
    if any(e["adapter"] == "validate" for e in entries):
        lib = externs(args)["bstr"]
        deps = hashlib.sha256(lib.read_bytes()).digest()
        flags += ["--extern", f"bstr={lib}"] + ["-L" + v for v in options(args, "-L")]
    version = subprocess.check_output([rustc, "-vV"], close_fds=False)
    tag = digest(version + deps + source.encode() + repr(flags).encode())
    obj = cache / f"pare_wraps_{tag}.o"
    check = obj.with_suffix(".sha256")
    if obj.exists() and check.is_file() and digest(obj.read_bytes()) == check.read_text():
        return obj, True
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as td:
        tmp = Path(td) / "wrap.o"
        subprocess.run([rustc, *flags, "-", "-o", tmp], input=source.encode(), check=True, close_fds=False)
        data = tmp.read_bytes()
        atomic(obj, data)
        atomic(check, digest(data).encode())
    return obj, False


def audit_binary(binary, certs, keys, suffix=""):
    data = binary.read_bytes()
    evidence = {}
    for key in sorted(keys):
        cert = certs[key]
        found = kernel.extract(data, (leaf_name(key) + suffix).encode(), cert["bytes_len"])
        if digest(found.code) != cert["bytes_sha256"]:
            raise ValueError(f"linked bytes differ for {key}")
        evidence[key] = {"offset": found.offset, "sha256": digest(found.code), "axioms": cert["axioms"]}
    return evidence


def shadow_source(args, overlay, certs, directory):
    """Explicit opt-in for a reviewed, monomorphized &[u8] caller only."""
    if os.environ.get("PARE_SHADOW") != "1":
        raise ValueError("shadow plan requires PARE_SHADOW=1")
    sources = [Path(a) for a in args if a.endswith(".rs") and Path(a).is_file()]
    if len(sources) != 1:
        raise ValueError("need exactly one Rust crate root")
    src = sources[0]
    original = src.read_bytes()
    ir = Path(overlay["caller_ir"]).read_bytes()
    if (
        digest(original) != overlay["source_sha256"]
        or digest(ir) != overlay["ir_sha256"]
        or overlay["bytes_sha256"] != certs[REV]["bytes_sha256"]
        or not re.search(rb"(?m)^define internal .*3bio9alphabets3dna7revcompRhRShE", ir)
        or re.search(rb"(?m)^declare .*3bio9alphabets3dna7revcomp", ir)
    ):
        raise ValueError("unverified or externally reachable revcomp caller")
    signature(certs[REV])
    call = b"bio::alphabets::dna::revcomp("
    if not original.count(call) or original.count(call) != overlay["calls"]:
        raise ValueError("revcomp call sites changed")
    source = original.replace(call, b"crate::__pare_revcomp(")
    source += f"""
fn __pare_revcomp(bytes: &[u8]) -> Vec<u8> {{
    if bytes.len() < 256 || !std::is_x86_feature_detected!("avx2") {{
        return bio::alphabets::dna::revcomp(bytes);
    }}
    unsafe extern "C" {{
        fn {leaf_name(REV)}(src: *const u8, dst: *mut u8, len: usize);
    }}
    let mut result = Vec::with_capacity(bytes.len());
    unsafe {{
        {leaf_name(REV)}(bytes.as_ptr(),result.as_mut_ptr(),bytes.len());
        result.set_len(bytes.len());
    }}
    result
}}
""".encode()
    shadow = directory / src.name
    shadow.write_bytes(source)
    for module in src.parent.glob("*.rs"):
        if module != src:
            (directory / module.name).symlink_to(module.resolve())
    return [str(shadow) if arg == str(src) else arg for arg in args]


def run(rustc, args):
    begin = perf_counter_ns()
    if args[-1:] == ["-"] and any(a.startswith("@") for a in args):
        args = [
            arg for a in args for arg in (Path(a[1:]).read_text().splitlines() if a.startswith("@") else [a])
        ]
    name = option(args, "--crate-name", "rust_out")
    out = output(args)
    lib = option(args, "--crate-type") in ("lib", "rlib") and "--test" not in args
    auto = os.getenv("PARE_AUTO") == "1"
    if lib:
        src = Path(os.environ.get("CARGO_MANIFEST_DIR", ".")) / "src"
        if not auto and (name not in PINS or not matches_sources(src, PINS[name])):
            os.execvp(rustc, [rustc, *args])
        start = perf_counter_ns()
        subprocess.run([rustc, *args, "--emit=llvm-ir,link"], check=True, close_fds=False)
        end = perf_counter_ns()
        rl = out.with_name("lib" + out.name + ".rlib")
        ir = out.with_suffix(".ll")
        if not ir.exists() or not rl.is_file():
            return
        if auto:
            flags = ["-C" + v for v in options(args, "-C") if v.startswith(
                ("target-cpu=", "target-feature=", "panic=", "opt-level=", "no-vectorize-"))]
            entries = pare_auto.discover(ir, certificates(), rustc, flags)
        else:
            entries = discover(name, src, ir.read_bytes(), certificates(), threshold=32 if name == "bstr" else 256)
        plan = {
            "schema": "pare.wrap.v1",
            "entries": entries,
            "auto": auto,
            "rlib_sha256": digest(rl.read_bytes()),
            "rustc_ns": end - start,
            "discovery_ns": perf_counter_ns() - end,
        }
        save(rl.with_suffix(".pare.json"), plan)
        return
    explicit = os.environ.get("PARE_PLAN")
    plans = []
    if explicit:
        plan = json.loads(Path(explicit).read_bytes())
        if name in plan["crates"]:
            plans.append(plan)
    else:
        for dep, rl in externs(args).items():
            path = rl.with_suffix(".pare.json")
            if (auto or dep in PINS) and path.is_file():
                plan = json.loads(path.read_bytes())
                if plan.get("auto", False) != auto:
                    continue
                if plan["rlib_sha256"] != digest(rl.read_bytes()):
                    raise ValueError("stale Pare library plan")
                plans.append(plan)
    if any(p["schema"] != "pare.wrap.v1" for p in plans):
        raise ValueError("unsupported Pare plan")
    entries = [e for p in plans for e in p["entries"]]
    overlay = plans[0].get("shadow_overlay") if explicit and plans else None
    if explicit and plans and not entries and not overlay:
        raise ValueError("empty explicit Pare plan")
    if not entries and not overlay:
        os.execvp(rustc, [rustc, *args])
    certs = certificates()
    check_entries(entries, certs)
    if explicit:
        owners = {ADAPTERS[e["adapter"]][0] for e in entries if e["adapter"] != "auto"}
        if any(e["adapter"] == "auto" for e in entries):
            if not any(rl.suffix == ".rlib" and digest(rl.read_bytes()) == plan.get("rlib_sha256")
                       for rl in externs(args).values()):
                raise ValueError("auto plan does not match linked rlib")
        if overlay:
            owners.add("bio")
        for owner in owners:
            rl = externs(args)[owner]
            expected = plan.get("rlibs", {}).get(owner, plan.get("rlib_sha256"))
            if digest(rl.read_bytes()) != expected:
                raise ValueError("plan does not match linked rlib")
    cache = Path(os.environ.get("PARE_CACHE", out.parent / "pare")).resolve()
    start = perf_counter_ns()
    extra = [REV] if overlay else []
    obj, hit = compile_object(rustc, args, cache, entries, certs, extra)
    flags = ["-C", f"link-arg={obj}"]
    for e in entries:
        flags += ["-C", "link-arg=-Wl,--wrap=" + e["symbol"]]
    link = perf_counter_ns()
    if overlay:
        parent = Path(os.environ.get("CARGO_TARGET_DIR", out.parent)) / "pare-shadow"
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as td:
            modified = shadow_source(args, overlay, certs, Path(td))
            subprocess.run([rustc, *modified, *flags], check=True, close_fds=False)
    else:
        subprocess.run([rustc, *args, *flags], check=True, close_fds=False)
    end = perf_counter_ns()
    lock = out.with_name(out.name + ".pare-lock.json")
    try:
        # --gc-sections discards wrappers for APIs the executable never uses.
        symbols = {
            line.split()[-1]
            for line in subprocess.check_output(["nm", "--defined-only", out]).splitlines()
            if line.strip()
        }
        live = [e for e in entries if ("__wrap_" + e["symbol"]).encode() in symbols]
        if not symbols or (explicit and live != entries):
            raise ValueError("stripped ELF or unreachable explicit plan")
        keys = {k for e in live for k in e["certificates"]}
        evidence = audit_binary(out, certs, keys | set(extra))
        info = {
            "schema": "pare.audit.v1",
            "integration": "elf_wrap",
            "entries": live,
            "unreached": [e["symbol"] for e in entries if e not in live],
            "binary": str(out.resolve()),
            "binary_sha256": digest(out.read_bytes()),
            "leaves": evidence,
            "object": obj.name,
            "cache_hit": hit,
            "plan_ns": start - begin,
            "object_ns": link - start,
            "rustc_ns": end - link,
            "audit_ns": perf_counter_ns() - end,
        }
        if any(e["adapter"] == "ascii" and e.get("short", e["threshold"] < 128) for e in live):
            info["short_leaves"] = audit_binary(out, certs, [ASCII], "_short")
        if overlay:
            info.update(integration="shadow_overlay", shadow_overlay=overlay)
        save(lock, info)
        if name == "rust_out" and live:
            save(cache / "doctests" / (info["binary_sha256"] + ".json"), info)
    except Exception:
        out.unlink(missing_ok=True)
        lock.unlink(missing_ok=True)
        raise


def plan_cli():
    parser = argparse.ArgumentParser(description="Discover complete wrappable LLVM definitions")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--auto", action="store_true")
    mode.add_argument("--strict-pins", action="store_true")
    parser.add_argument("ir", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--crate")
    parser.add_argument("--src", type=Path)
    parser.add_argument("--rlib", type=Path)
    parser.add_argument("--consumer", action="append", default=[])
    parser.add_argument("-C", dest="flags", action="append", default=[])
    args = parser.parse_args()
    certs = certificates()
    if args.auto:
        flags = ["-C" + v for v in args.flags]
        entries = pare_auto.discover(args.ir, certs, flags=flags)
        if not flags:
            native = pare_auto.discover(args.ir, certs, flags=["-Ctarget-cpu=native"])
            entries = list({e["symbol"]: e for e in entries + native}.values())
    else:
        if args.crate not in PINS or not args.src or not matches_sources(args.src, PINS[args.crate]):
            parser.error("--strict-pins requires a reviewed --crate and matching --src directory")
        entries = discover(args.crate, args.src, args.ir.read_bytes(), certs, threshold=32 if args.crate == "bstr" else 256)
    check_entries(entries, certs)
    plan = dict(schema="pare.wrap.v1", entries=entries, crates=args.consumer, auto=args.auto)
    if args.rlib:
        plan["rlib_sha256"] = digest(args.rlib.read_bytes())
    if args.out:
        save(args.out, plan)
    else:
        print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    try:
        if sys.argv[1].startswith("--"):
            plan_cli()
        else:
            run(sys.argv[1], sys.argv[2:])
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
    except (OSError, KeyError, IndexError, ValueError) as error:
        sys.exit(f"pare-rustc: {error}")

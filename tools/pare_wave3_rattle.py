"""Certify Wave 3 in fresh projects, then benchmark the exact ELFs on one CPU."""

import argparse
import importlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import kernel
import pare_bytes_rattle as scans
import pare_cert_store as store
import pare_fp_ai_rattle as fp
import pare_series_rattle as shared

import proof

ROOT = proof.ROOT
TOOLS = ROOT / "tools"
SCAN = scans.ONE
GROUPS = ("fp64", "bitset", "checked")
FLAGS = ["rustc", *shared.RUST_FLAGS]
MEMCHR = "2.8.4"


def families():
    yield "bytes", SCAN, scans
    for group in GROUPS:
        factory = importlib.import_module(f"pare_{group}_rattle")
        for kind in factory.KINDS:
            yield "fp" if group == "fp64" else group, kind, factory


def word_bridge(args, width, *, no_wrap=False):
    """SysV thin pointers with one common count and a usize result."""
    names = args.split()
    extra = ", exact, mathematical" if no_wrap else ""
    bound = (
        f"\n    × (n < 2 ^ 58 → answer {args} n ≡ mathematical {args} n)"
        if no_wrap
        else ""
    )
    term = f", exact {args} n" if no_wrap else ""
    regs = ["rdi", "rsi", "rdx", "rcx"]
    layout = "".join(
        f"  end_{x} : e.general {r} + {width} * n < 2 ^ 64\n"
        for x, r in zip(names, regs)
    )
    passed = "(h.count, (h.alignment, h.frame, (omega h.stack_end, omega)))"
    for x in reversed(names):
        passed = f"((h.end_{x}, h.size), {passed})"
    return f"""from Prim.Native.Nat use ℕ, ◌%◌, ◌*◌, ◌+◌, ◌<◌, ◌^◌, ◌≤◌
from Rattle.Code use body, code
from Rattle.Linked use linked_bytes
from Rattle.Proof use call, implements, answer{extra}
from RattleAssembly.Calls use Computes, Entry, Passes, word
from RattleAssembly.State use {", ".join(regs[: len(names) + 1])}, rsp, size64
from RattleAssembly.Encoding use assemble
from std.Bool use false
from std.List use [], ◌∷◌
from std.Option use some
from std.Path use refl, ◌≡◌
{shared.ENCODING}
pub record Layout (e : Entry) (n : ℕ) : Type 0 where
{layout}  size : {width} * n < 2 ^ 63
  count : e.general {regs[len(names)]} ≡ n
  alignment : e.general rsp % 16 ≡ 8
  frame : 1024 ≤ e.general rsp
  stack_end : e.general rsp + 8 < 2 ^ 64

pub bridge : ({args} : ℕ → ℕ) (n : ℕ)
    → (assemble false body.code ≡ some [ LINKED_BYTES ])
    × ((e : Entry) → Layout e n → Passes e (call {args} n) 0 0)
    × Computes code (call {args} n) (some (word size64 (answer {args} n))){bound}
bridge {args} n = (encoding, (λ e h. {passed}), implements {args} n{term})
"""


def signature(abi):
    params, sep, result = abi.partition(" -> ")
    return f"({params}){sep}{result}"


def compile_rust(out, symbol, abi, code, tests):
    asm = scans.rust_module({symbol: code}).removeprefix(scans.RUST_API)
    extern = f'unsafe extern "C" {{fn {symbol}{signature(abi)};}}\n'
    harness = (TOOLS / "wave3_bench.rs").read_text() + tests.replace("KERNEL", symbol)
    (out / "main.rs").write_text(asm + extern + harness)
    flags = []
    if symbol == SCAN:
        (src,) = (Path.home() / ".cargo/registry/src").glob(
            f"*/memchr-{MEMCHR}/src/lib.rs"
        )
        scans.checked(
            out,
            out / "memchr.log",
            [
                "rustc",
                "--edition=2021",
                *shared.RUST_FLAGS[1:],
                "--crate-name",
                "memchr",
                "--crate-type",
                "rlib",
                "--cfg",
                'feature="std"',
                "--cfg",
                'feature="alloc"',
                src,
                "-o",
                "libmemchr.rlib",
            ],
        )
        flags = ["--extern", "memchr=libmemchr.rlib"]
    scans.checked(out, out / "build.log", [*FLAGS, *flags, "main.rs", "-o", "bench"])
    for name in (symbol, "native"):
        scans.checked(
            out,
            out / f"{name}.asm",
            [
                "objdump",
                "-d",
                "-Mintel",
                f"--disassemble={name}",
                "bench",
            ],
        )


def controls(out, factory, kind, found, symbol):
    elf = (out / "bench").read_bytes()
    if kind == SCAN:
        return scans.controls(out, kind, elf, found)
    ops = factory.instructions(kind)
    results = []
    for name, target, old, new in factory.mutations(kind):
        if ops.count(old) != 1:
            raise ValueError(f"ambiguous mutation {old}")
        changed = ops.copy()
        changed[ops.index(old)] = new
        code = getattr(factory, "code_module", shared.code_module)(changed)
        result = scans.reject(out, name, target, code, "Code")
        results.append(dict(result, edits={old: new}))
    damaged = bytearray(elf)
    damaged[found.offset + len(found.code) - 1] ^= 1
    altered = kernel.extract(bytes(damaged), symbol.encode(), len(found.code)).code
    if altered == found.code:
        raise AssertionError("missed symbol")
    results.append(
        scans.reject(
            out, "elf-byte", "encoding", shared.linked_module(altered), "Linked"
        )
    )
    return results


def identity(kind, factory):
    if kind == SCAN:
        return kind, "src: *const u8, len: usize, needle: u8 -> usize"
    return "pare_" + kind, factory.abi(kind)


def modules(kind, factory):
    if kind == SCAN:
        return {
            "Code": shared.code_module(scans.instructions(kind)),
            "Export": shared.EXPORT,
            "Bytes": (ROOT / "proof/synthesis/Bytes.antt").read_text(),
            "Proof": scans.scanner(kind),
        }
    return {"Export": shared.EXPORT, **factory.modules(kind)}


def bridge(kind, factory, code):
    if kind == SCAN:
        return scans.bridge(kind, code)
    return factory.bridge(kind).replace("LINKED_BYTES", ", ".join(map(str, code)))


def verify(root, family, kind, factory):
    out = root / kind
    out.mkdir(parents=True, exist_ok=False)
    symbol, abi = identity(kind, factory)
    shared.project(shared.UPSTREAM, out, modules(kind, factory))
    code = fp.assemble(out)
    (out / "code.bin").write_bytes(code)
    tests = (
        SCAN_TEST
        if kind == SCAN
        else importlib.import_module("test_" + factory.__name__).harness(kind)
    )
    compile_rust(out, symbol, abi, code, tests)
    found = shared.check_linked(
        out, shared.UPSTREAM, symbol, code, bridge(kind, factory, code), both=True
    )
    path = out / "verification.json"
    meta = json.loads(path.read_text())
    meta.update(
        abi=abi, family=family, controls=controls(out, factory, kind, found, symbol)
    )
    if scans.digest((out / "bench").read_bytes()) != meta["elf_sha256"]:
        raise ValueError("ELF changed during verification")
    test = scans.checked(out, out / "test.log", ["./bench"])
    if "differential=passed" not in test:
        raise AssertionError("missing native tests")
    path.write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"{kind}: differential passed, {len(meta['controls'])} negative controls",
        flush=True,
    )


def benchmark(out, cpu):
    meta = json.loads((out / "verification.json").read_text())
    if (
        scans.digest((out / "bench").read_bytes()) != meta["elf_sha256"]
        or not meta["controls"]
    ):
        raise ValueError("uncertified ELF")
    log = scans.checked(
        out, out / "bench.log", ["taskset", "-c", str(cpu), "./bench", "--bench"]
    )
    (out / "cpu.txt").write_text(f"{cpu}\n")
    for line in log.splitlines():
        if line.startswith("baseline="):
            print(out.name, line, flush=True)


def audit_controls(out, factory, kind, results):
    expected = [(name, target) for name, target, *_ in factory.mutations(kind)]
    expected.append(("elf-byte", "encoding"))
    if [(m["name"], m["target"]) for m in results] != expected:
        raise ValueError(f"missing mutation evidence for {kind}")
    for row in results:
        name, target = row["name"], row["target"]
        front = (out / f"{name}.antt.log").read_text()
        if not re.search(rf"{row['antt']}: .*?in `{target}`", front):
            raise ValueError(f"missing front-end refusal for {kind}/{name}")
        module = "Bridge" if name == "elf-byte" else "Proof"
        for mode, checker in (("both", "new"), ("proved", "proved")):
            core = (out / f"{name}.{mode}.log").read_text()
            if (
                row[mode] != "TypeMismatch"
                or f"kernel: {checker}" not in core
                or f"TypeMismatch: in the check of `Rattle.{module}.{target}"
                not in core
            ):
                raise ValueError(f"missing {checker} refusal for {kind}/{name}")


def harvest(out, family, kind, factory):
    """Recheck a local run against the generator, checker logs and linked image."""
    meta = json.loads((out / "verification.json").read_text())
    symbol, abi = identity(kind, factory)
    key = f"{family}:{kind}"
    core = (out / "antt-core.log").read_text()
    front = (out / "antt.log").read_text()
    if (
        meta["rattle"] != proof.REV
        or meta["family"] != family
        or meta["symbol"] != symbol
        or meta["abi"] != abi
        or meta["axioms"] != []
        or meta["rustflags"] != shared.RUST_FLAGS
        or meta["elf_sha256"] != scans.digest((out / "bench").read_bytes())
        or meta["proof_oantt_sha256"]
        != scans.digest((out / "cache/Rattle.Proof.oantt").read_bytes())
        or meta["antt_sha256"] != scans.digest((scans.BINS / "antt").read_bytes())
        or meta["antt_core_sha256"]
        != scans.digest((scans.BINS / "antt-core").read_bytes())
        or "differential=passed" not in (out / "test.log").read_text()
        or not all(
            s in core
            for s in (
                "kernel: new",
                "kernel: proved",
                "axioms: none",
                "\npassed",
                f'statement of "Rattle.Bridge.bridge": {meta["bridge_statement"]}',
            )
        )
    ):
        raise ValueError(f"verification mismatch for {key}")
    audit_controls(out, factory, kind, meta["controls"])
    cert = store._extract_beyond_cert(key, family, abi, out, symbol)
    code = bytes.fromhex(cert["bytes_hex"])
    src = modules(kind, factory)
    src["Linked"] = shared.linked_module(code)
    src["Bridge"] = bridge(kind, factory, code)
    for name, expected in src.items():
        if (out / f"src/{name}.antt").read_text() != expected or not re.search(
            rf"src/{name}\.antt: [1-9]\d* declaration\(s\) admitted, 0 rejected, 0 with holes",
            front,
        ):
            raise ValueError(f"changed or incomplete {key}/{name}")
    if fp.assemble(out) != code or (out / "code.bin").read_bytes() != code:
        raise ValueError(f"assembly differs from ELF for {key}")
    return cert


def export(root):
    import tempfile

    from merge_ood_certs import merge, read

    entries = [harvest(root / k, f, k, factory) for f, k, factory in families()]
    entries.sort(key=lambda c: c["cert_key"])
    delta = {
        "schema_version": "pare.certs.v1",
        "rattle_commit": proof.REV,
        "axioms": [],
        "count": len(entries),
        "certificates": entries,
    }
    base = ROOT / "certs/pare_certs.json"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "wave3_certs_delta.json"
        path.write_text(json.dumps(delta, indent=2) + "\n")
        old, new = read(base), read(path)
        if old.keys() & new.keys():
            raise ValueError("Wave 3 must only add keys")
        merge(base, path, Path(tmp))
        if read(Path(tmp) / "pare_certs.json") != old | new:
            raise ValueError("temporary merge lost certificates")
        (ROOT / "certs" / path.name).write_bytes(path.read_bytes())


SCAN_TEST = r"""
#[inline(never)]
#[unsafe(no_mangle)]
pub fn native(src: &[u8], needle: u8) -> usize {
    src.iter().position(|&b| b == needle).unwrap_or(src.len())
}

// The middle page is read-only and zero-filled. A stray access on either
// side faults even when reading an extra byte would leave the result intact.
fn check_edges() {
    unsafe extern "C" {
        fn getpagesize() -> i32;
        fn mmap(addr: *mut u8, n: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
        fn mprotect(p: *mut u8, n: usize, prot: i32) -> i32;
        fn munmap(p: *mut u8, n: usize) -> i32;
    }
    unsafe {
        let n = getpagesize() as usize;
        let base = mmap(std::ptr::null_mut(), 3*n, 0, 0x22, -1, 0);
        assert_ne!(base as isize, -1);
        let p = base.add(n);
        assert_eq!(mprotect(p, n, 1), 0);
        for len in 0..=512 {
            for src in [p, p.add(n-len)] {
                assert_eq!(KERNEL(src, len, 1), len);
            }
        }
        assert_eq!(munmap(base, 3*n), 0);
    }
}

fn main() {
    assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("bmi1"));
    check_edges();
    for n in 0..=512 {
        let mut buf = vec![0u8; n+31];
        let a = &mut buf[n%32..][..n];
        for needle in [0, 1, 128, 255] {
            a.fill(!needle);
            for j in 0..n {
                a[j] = needle;
                assert_eq!(unsafe { KERNEL(a.as_ptr(), n, needle) }, j);
                a[j] = !needle;
            }
            for j in (0..=n).rev() {
                if j < n {a[j] = needle;}
                assert_eq!(unsafe { KERNEL(a.as_ptr(), n, needle) }, j);
            }

        }
    }
    let raw = words(8192, 397);
    let random = raw.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>();
    for k in 0..=255 {
        assert_eq!(unsafe {KERNEL(random.as_ptr(),random.len(),k)}, native(&random,k));
    }
    println!("differential=passed");
    if !std::env::args().any(|v| v=="--bench") {return;}
    for n in [40, 1024, 65536, 4194304] {
        let mut bytes = vec![b'A'; n+64];
        let a = &*aligned(&mut bytes, n);
        let k = b'\n';
        let scan = || unsafe { KERNEL(black_box(a.as_ptr()), black_box(n), black_box(k)) };
        paired("rust", n, || native(black_box(a),black_box(k)), scan);
        paired("memchr", n,
               || memchr::memchr(black_box(k),black_box(a)).unwrap_or(n), scan);
    }
}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "bench", "export"))
    parser.add_argument("kind", nargs="?", default="all")
    parser.add_argument("--out", type=Path, default=ROOT / "target/wave3")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--cpu", type=int, default=8)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.action == "export":
        if args.kind != "all":
            parser.error("export requires a complete run")
        export(out)
        return
    selected = [row for row in families() if args.kind in ("all", *row[:2])]
    if not selected:
        parser.error("unknown kernel")
    if args.action == "verify":
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(lambda row: verify(out, *row), selected))
    else:
        for _, kind, _ in selected:
            benchmark(out / kind, args.cpu)


if __name__ == "__main__":
    main()

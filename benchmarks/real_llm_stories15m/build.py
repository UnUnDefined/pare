"""Build directly with rustc, checking the Pare lock and the linked code."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter_ns

import reference
from reference import D

B = Path("benchmarks/real_llm_stories15m")
GEN = D / "generated"
PARE = Path("target/release/pare-fast")
CPU = os.environ["BENCH_CPU"]
FLAGS = ["rustc", "--edition=2021", "-C", "opt-level=3", "-C", "target-cpu=native"]
EXPECTED = {
    "llm_dot_u8_i8": ("ai:dot_u8_i8_i32", 273),
    "llm_dot_u7_i8": ("ai:dot_u7_i8_vpmaddubsw", 265),
    "llm_dot_i16": ("ai:dot_i16_i32", 186),
    "llm_fma_saxpy": ("fp:fma_saxpy_f32", 161),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def timed(*args):
    start = perf_counter_ns()
    subprocess.run(args, check=True)
    return perf_counter_ns() - start


def lift():
    store = json.loads(Path("certs/pare_certs.json").read_text())
    certs = {c["cert_key"]: c for c in store["certificates"]}
    assert store["axioms"] == [] and len(certs) == len(store["certificates"]) == store["count"] >= 41
    assert all(c["axioms"] == [] for c in certs.values())
    verify = output(PARE, "--verify-all")
    print(verify)
    assert f"ALL {len(certs)} " in verify
    source = B / "kernels.rs"
    elapsed = timed(PARE, source, "--out", GEN)
    lock = json.loads((GEN / "pare.lock.json").read_text())
    assert lock["source_sha256"] == sha(source.read_bytes())
    assert lock["verified_hits"] == 4 and lock["cache_misses"] == 0
    assert len(lock["kernels"]) == 4
    assert {k["function"]: (k["canonical_ir"], k["bytes"]) for k in lock["kernels"]} == EXPECTED
    for k in lock["kernels"]:
        assert k["gate"] == "promoted_rattle" and k["axioms"] == []
        cert = certs[k["canonical_ir"]]
        assert k["bytes_sha256"] == cert["bytes_sha256"] == sha(bytes.fromhex(cert["bytes_hex"]))
        assert k["bridge_sha256"] == cert["bridge_sha256"]
        assert sha((GEN / (k["function"] + ".rs")).read_bytes()) == k["emitted_sha256"]
    return dict(lock=lock, verify=verify, pare_wall_ns=elapsed)


def check_linked(exe, lock):
    # Map each symbol's virtual address to a file offset in the ELF .text section.
    section = next(l.split() for l in output("objdump", "-h", exe).splitlines()
                   if l.split()[1:2] == [".text"])
    delta = int(section[5], 16) - int(section[3], 16)
    symbols = {f[3]: f[:2] for line in output("nm", "-S", exe).splitlines()
               if len(f := line.split()) == 4}
    data = exe.read_bytes()
    for k in lock["kernels"]:
        addr, size = symbols[k["symbol"] + "__" + k["function"]]
        offset = int(addr, 16) + delta
        n = int(size, 16)
        assert n == k["bytes"] and sha(data[offset:offset+n]) == k["bytes_sha256"]
        if k["function"] in ("llm_dot_u8_i8", "llm_dot_u7_i8"):
            # Rust also emits an alias at this address. Disassemble the exact
            # audited range so objdump cannot choose the other symbol.
            asm = output("objdump", "-d", "-Mintel", "--start-address=0x" + addr,
                         "--stop-address=" + hex(int(addr, 16) + n), exe)
            # The 32-element remainder loop must itself contain a vector dot.
            marker = "lea    r8,[rcx+0x20]"
            assert asm.count(marker) == 1
            tail = asm.split(marker)[1].split("vextract")[0]
            assert "vpmaddwd" in tail and "ymm" in tail
            assert ("vpmaddubsw" in tail) == (k["function"] == "llm_dot_u7_i8")


# Secondary experiment only. No unchecked constructor and no mutable access.
# The generated wrappers used in the primary comparison are never modified.
ASCII = """
#[derive(Clone, Copy)]
pub struct Ascii<'a>(&'a [u8]);
impl<'a> Ascii<'a> {
    pub fn new(a: &'a [u8]) -> Self {
        assert!(a.is_ascii());
        Self(a)
    }
}
"""


def hoisted_copy(src, dst):
    s = src.read_text()
    signature = "pub fn llm_dot_u7_i8(a: &[u8],"
    assert s.count(signature) == 1 and "assert!(a.is_ascii());" in s
    s = s.replace(signature, "pub fn llm_dot_u7_i8(Ascii(a): Ascii<'_>,")
    dst.write_text(s.replace("assert!(a.is_ascii());", "") + ASCII)
    return dst


def backend(pare, hoist, name):
    if not pare:
        src = B / "kernels.rs"
        return hoisted_copy(src, D / "native_hoist.rs") if hoist else src
    root = D / (name + ".rs")
    lines = []
    for i, fn in enumerate(EXPECTED):
        src = GEN / (fn + ".rs")
        if hoist and fn == "llm_dot_u7_i8":
            src = hoisted_copy(src, D / "pare_ascii.rs")
        lines.append(f'#[path="{src}"] mod k{i}; pub use k{i}::*;')
    root.write_text("\n".join(lines) + "\n")
    return root


def build_rust(pare, hoist, meta):
    name = ("pare" if pare else "native") + ("-hoist" if hoist else "")
    src = backend(pare, hoist, name)
    exe = D / name
    lib = D / ("lib" + name + ".rlib")
    flags = FLAGS + ([] if pare else ["-Funsafe-code"])
    lib_ns = timed(*flags, "--crate-name", "kernels", "--crate-type", "rlib", src, "-o", lib)
    args = [*FLAGS, B / "main.rs", "--extern", f"kernels={lib}"]
    if hoist:
        args.extend(["--cfg", "hoist"])
    main_ns = timed(*args, "-o", exe)
    meta["rustc_ns"][name] = [lib_ns, main_ns]
    if pare:
        check_linked(exe, meta["lock"])
    with (D / (name + ".asm")).open("w") as asm:
        subprocess.run(["objdump", "-d", "-C", "-M", "intel", exe], stdout=asm, check=True)
    tests = D / (name + "-tests")
    timed(*args, "--test", "-o", tests)
    timed("taskset", "-c", CPU, tests, "--test-threads=1")
    subprocess.run(["taskset", "-c", CPU, exe, "check-export"], cwd=D, check=True)
    print(name, "built and checked")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable Python assertions")
    info = lift()
    info.update(rustc=output("rustc", "-Vv"), gcc=output("gcc", "--version").splitlines()[0],
                branch=output("git", "branch", "--show-current"), head=output("git", "rev-parse", "HEAD"),
                flags=FLAGS, rustc_ns={}, cpu=CPU, uname=output("uname", "-sr"))
    assert "target_feature=\"avx2\"" in output("rustc", "-Ctarget-cpu=native", "--print", "cfg")
    assert "target_feature=\"fma\"" in output("rustc", "-Ctarget-cpu=native", "--print", "cfg")
    reference.build()
    for hoist in [False, True]:
        for pare in [False, True]:
            build_rust(pare, hoist, info)
    files = [PARE, Path("certs/pare_certs.tsv"), Path("certs/pare_certs.json"),
             *(D / file for file in ["stories15M.bin", "stories15M_q80.bin", "tokenizer.bin",
                                      "run.c", "runq.c", "native", "pare", "native-hoist", "pare-hoist"])]
    info["hashes"] = {str(f): sha(f.read_bytes()) for f in files}
    (D / "build.json").write_text(json.dumps(info, indent=2) + "\n")

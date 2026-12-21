"""End-to-end build of a Rust source into two shared objects: original IR and rewritten IR.

Testing and benchmarking only.  Both objects are produced from LLVM IR by the same
`pare-llvm compile-ll --verify`, so a difference in behaviour is the rewrite's.

    rustc --emit=llvm-ir          source.rs  ->  source.ll
    ir_rewrite.rewrite            source.ll  ->  source.co.ll
    pare-llvm compile-ll --verify each       ->  .o
    proof.embed                   kernels    ->  kernels.o
    cc -shared                    .o [+ kernels.o] + libcore  ->  .so

The source must be `#![no_std]` with `extern "C"` entry points: the objects are
then linked against `libcore` alone.
"""

from __future__ import annotations

from dataclasses import dataclass
import glob
import os
from pathlib import Path
import subprocess
from typing import Dict, List, Sequence, Tuple

from . import ir_rewrite, proof

ROOT = Path(__file__).resolve().parents[2]
PARE_LLVM = ROOT / "target" / "release" / "pare-llvm"

PRELUDE = """\
#![no_std]
#![allow(clippy::missing_safety_doc, unused_unsafe)]
extern "C" { fn abort() -> !; }
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! { unsafe { abort() } }

const fn table_reflected(poly: u32) -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 { c = if c & 1 != 0 { (c >> 1) ^ poly } else { c >> 1 }; k += 1; }
        t[i] = c;
        i += 1;
    }
    t
}
const fn table_normal(poly: u32) -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = (i as u32) << 24;
        let mut k = 0;
        while k < 8 { c = if c & 0x8000_0000 != 0 { (c << 1) ^ poly } else { c << 1 }; k += 1; }
        t[i] = c;
        i += 1;
    }
    t
}
"""


@dataclass
class Built:
    original: Path
    rewritten: Path
    ir: Path
    rewritten_ir: Path
    sites: List[Dict[str, object]]
    kernels: Dict[str, object]
    rejected: Dict[str, int]


def run(cmd: Sequence[object], **kw) -> subprocess.CompletedProcess:
    done = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kw)
    if done.returncode:
        raise RuntimeError(f"{' '.join(map(str, cmd[:3]))} failed:\n{done.stdout}{done.stderr}"[-3000:])
    return done


def rust_ir(source: str, workdir: Path, name: str, opt: str = "3",
            flags: Sequence[str] = ("-C", "target-cpu=native")) -> Path:
    workdir.mkdir(parents=True, exist_ok=True)
    rs, ll = workdir / f"{name}.rs", workdir / f"{name}.ll"
    rs.write_text(source)
    run(["rustc", "--edition", "2021", "--crate-type", "lib", "--crate-name", name,
         "-C", f"opt-level={opt}", "-C", "panic=abort", "-C", "codegen-units=1", *flags,
         "--emit=llvm-ir", "-o", ll, rs])
    return ll


def compile_ll(ll: Path, obj: Path) -> Path:
    """`LLVMVerifyModule` and native code generation by rustc's own LLVM."""
    run([PARE_LLVM, "compile-ll", ll, "--verify", "-o", obj])
    return obj


def core_archives() -> List[str]:
    sysroot = run(["rustc", "--print", "sysroot"]).stdout.strip()
    lib = os.path.join(sysroot, "lib", "rustlib", "x86_64-unknown-linux-gnu", "lib")
    found = sorted(glob.glob(os.path.join(lib, "libcore-*.rlib"))
                   + glob.glob(os.path.join(lib, "libcompiler_builtins-*.rlib")))
    if len(found) < 2:
        raise RuntimeError("libcore not found under " + lib)
    return found


def shared(objects: Sequence[Path], so: Path) -> Path:
    # libcore's unwind tables name the personality routine.  With panic=abort it is
    # never called; give the linker a definition that traps.
    stub = so.with_suffix(".eh.o")
    subprocess.run(["as", "--64", "-o", str(stub)], check=True, input=(
        '.section .note.GNU-stack,"",@progbits\n.text\n.globl rust_eh_personality\n'
        ".hidden rust_eh_personality\n.type rust_eh_personality,@function\n"
        "rust_eh_personality:\n    ud2\n").encode())
    run(["cc", "-shared", "-fPIC", "-o", so, *objects, stub, *core_archives(),
         "-Wl,--no-undefined", "-lc"])
    return so


def build(source: str, workdir: Path, name: str = "shapes", opt: str = "3",
          flags: Sequence[str] = ("-C", "target-cpu=native"), prove: bool = True,
          mutate=None) -> Built:
    """Both shared objects for `source`.  `mutate(ir_text) -> ir_text` edits the IR first."""
    ll = rust_ir(source, workdir, name, opt, flags)
    text = ll.read_text()
    if mutate is not None:
        text = mutate(text)
        ll = workdir / f"{name}.mut.ll"
        ll.write_text(text)
    new_text, sites, kernels, rejected = ir_rewrite.rewrite(text, prove=prove)
    new_ll = workdir / f"{name}.co.ll"
    new_ll.write_text(new_text)
    original = shared([compile_ll(ll, workdir / f"{name}.o")], workdir / f"lib{name}_orig.so")
    objects = [compile_ll(new_ll, workdir / f"{name}.co.o")]
    if kernels:
        objects.append(proof.embed(kernels, workdir / f"{name}.kernels.o"))
    rewritten = shared(objects, workdir / f"lib{name}_co.so")
    return Built(original, rewritten, ll, new_ll, sites, kernels, dict(rejected))


def disassemble(obj: Path, symbol: str) -> str:
    out = run(["objdump", "-d", "--no-show-raw-insn", "-M", "intel", obj]).stdout
    start = out.find(f"<{symbol}>:")
    if start < 0:
        return ""
    end = out.find("\n\n", start)
    return out[start:end if end > 0 else len(out)]

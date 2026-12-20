# Pare loop rewriting on x86-64 Linux

This mode consumes optimized rustc IR. It uses the LLVM C API from the active
compiler's sysroot to parse, modify, verify and emit native objects. It adds
no Cargo dependencies. The measured configuration uses nightly-2026-08-15
with LLVM 23.1, Python 3, GNU binutils and a native AVX2/BMI1/POPCNT CPU.
Use the resulting binaries on a compatible CPU. The runtime guard tests
length only.

## Run a project

Use a fresh target directory when changing wrapper settings, plans or tools.
Cargo does not fingerprint all wrapper inputs. From the Pare checkout, set
`PROJECT` to a trusted package directory and `PARE_CRATES` to the Rust
crate names to scan. The optional comma-separated list restricts rewriting.
Final links still get the archive and ELF audit for transitive dependencies.

```sh
export RUSTUP_TOOLCHAIN=nightly-2026-08-15
export CARGO_TARGET_DIR="$(mktemp -d)"
export PARE_MODE=ir PARE_CRATES=my_library
export RUSTFLAGS="-Ctarget-cpu=native -Ccodegen-units=1"
python3 tools/pare_cargo_wrap.py test --release --locked --manifest-path "$PROJECT/Cargo.toml"
```

The helper builds `pare-ir`, `pare-llvm`, and `pare-rustc`. It sets
`PARE_ENABLE=1`, `RUSTC_WRAPPER` and rustdoc's nightly
`-Zunstable-options --test-builder-wrapper=$RUSTC_WRAPPER` so doctests also link and
audit the archive. For a control build, set `PARE_ROUNDTRIP=1` to recompile
the selected modules unchanged. The default mode remains `wrap`.

The driver preserves Cargo's emit kinds, requests LLVM IR alongside them and
checks the current CGU names against both `ar t` and the LLVM module IDs.
It runs `ar rs` on a staged copy, compares the member list and reads back
each replaced object before publishing. A compiler-linker shim substitutes
matching CGUs for executables built directly from source, including library
unit tests. Use normal native objects, unstripped executables and no cross-crate
LTO. The driver requires compiler-selected IR output paths.

## Reproduce a single change

```sh
cargo build --release --locked --bin pare-llvm
python3 tools/pare_cert_archive.py --certs certs/pare_certs.json -o target/libpare_certs.a
target/release/pare-llvm rewrite-ll input.ll --plan input.plan.json -o target/rewritten.ll
target/release/pare-llvm compile-ll target/rewritten.ll --cpu native --opt 3 --verify -o target/rewritten.o
```

`compile-ll` always validates the input. It uses PIC, the default code model
and the host CPU and features. The optimization level controls machine code
generation. The input has already been optimized by rustc.

The wrapper saves a `.plan.json` for each matched module. Use `PARE_PLAN`
to supply a trusted plan for a single selected compilation. The JSON format
accepts unescaped ASCII strings, unsigned integers, arrays and objects. The
following plan describes the checked-in private count loop. Replace the digest
placeholder with the SHA-256 of the exact bytes of `tools/llvm_fixtures/count.ll`.

```json
{
  "schema": "pare.llvm.v1",
  "input_sha256": "INPUT_SHA256",
  "sites": [{
    "function": "count",
    "preheader": "pre",
    "header": "loop",
    "exit": "exit",
    "args": ["%p", "%n", "%key"],
    "cert": "bytes:count_byte",
    "threshold": 64,
    "result": "%sum"
  }]
}
```

The certificate key selects the embedded ABI, length argument and symbol.
Function and block names omit sigils. The header is the entry to the entire
cyclic region, which may include a vector dispatch or unroll prologue.
The selected branch edge must be unique. A conditional preheader retains
its original other edge. A fast path branches to the common exit, and the
original region handles short inputs. Use `result` for an exit PHI or a value
returned directly at the exit. Additional exit PHIs can be bound with
`"incoming": {"%other": "%existing", "%second": "$result"}`. Omit the result
for in-place operations. For chunked byte scans, `chunks` equal to the
certified stride rounds the call length down to preserve a partial last chunk.

## Evidence and limits

The automatic planner uses `pare-ir` findings to select candidates. It compiles
reference loops and compares the entire region including branches, operand
sharing, induction, tails, stores and exit PHIs up to local renaming, PHI
ordering and selected metadata. Current witnesses cover first non-ASCII,
zipped Hamming distance and byte prefix additions. Unknown shapes stay native.
An explicit plan authorizes the semantic substitution and requires independent
review of the region, operand provenance, memory bounds and leaf preconditions.
LLVM verification checks IR validity and dominance. It cannot prove that the
chosen operation implements the source semantics.

The archive builder checks all stored machine code hashes, empty axiom lists
and agreement with the reviewed TSV, then checks the aligned sections of
the generated object. It uses the existing proof records without rerunning
the checkers. Each `.pare-lock.json` records the linked executable digest
and every live leaf's symbol, address, offset, size and SHA-256. Linker GC
can discard unused leaves. A `.pare-ir.json` records per-CGU timings and
object digests. A failed verification never publishes rewritten IR.

Run `python3 tools/test_pare_llvm_rewrite.py` with the two Train checkouts
and cached locked dependencies. It writes the raw samples, module reports
and audit evidence under a fresh `target/llvm-*/` directory. The upstream
test runner uses copied fixtures for relative writes. The benchmarks time
decoder construction, header parsing and `next_frame` with a reusable output
buffer. File reads and reference image generation are outside the timed loop.

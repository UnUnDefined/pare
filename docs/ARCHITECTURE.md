# Architecture

What the code does today, what is wrong with it, and the order in which to rebuild it. Everything that was here before the reset is on the Git tag `archive/pre-cleanup-iter15`.

## One build

```
cargo ──> pare-rustc ──> pare_llvm_driver.py ──> rustc (unchanged native build)
                                 │
          optimized IR of each codegen unit (CGU)
                                 │
          pare_inline_vec        opt-in: slice facts, so LLVM vectorizes more
          cegis_vec              byte loops, with shortstr for short inputs
          loopsynth              64-bit carry chains, ASCII scans
          math_synth             CRC-32, borrow chains, dot products
          codec_opt              match copies, copy or fill with CRC
                                 │
          pare-llvm compile-ll   rustc's own LLVM, checks every kernel call
          pare_x86opt            opt-in: rewrites instructions in the object
                                 │
          swap objects into the rlib or the link ──> audit the ELF ──> .pare-lock.json
```

Each synthesis pass has the same shape: find the loop in the IR, synthesize a kernel, prove its machine code, call it from the IR, and embed its bytes in an object of its own.

## Rules any redesign must keep

1. **No hit, no change.** A CGU that no pass changes keeps rustc's object byte for byte. Asking rustc for IR must not change its codegen or its CGU partitioning.
2. **IR belongs to its object.** The module ID, a fresh file stamp and the archive member name must agree, or the CGU is left alone. ThinLTO and fat LTO are handled at link time.
3. **All or nothing per CGU.** A failure anywhere in the pass chain keeps the original object. `PARE_STRICT=1` turns it into a build failure. A bad `math_synth` or `codec_opt` certificate always stops the build.
4. **The executable is the evidence.** Kernels are read back out of the linked ELF and compared with the certified bytes. An unknown `__pare_*` symbol or a changed byte deletes the output.
5. **Kernel bytes come from the synthesizer, not from LLVM.** What was proved is what is linked. The one exception is `shortstr`: its steps are proved as IR and compiled by LLVM.

## What is wrong with it

- **Five x86 models.** Each synthesis pass has its own hand-written instruction semantics, AnTT runner and proof cache, and `pare_x86opt` has a fifth set. A model bug has to be found and fixed once per copy.
- **Loops are matched in printed IR.** The passes parse LLVM's text, each with its own reader. The wrong-code bugs in the two audits were mostly here: a correct kernel, called where its assumptions do not hold.
- **The best proofs are not connected.** The Tier A theorem covers the exact `adx_add_carry` bytes that `loopsynth` links, but the build does not use it. Most kernels are proved only for a fixed list of lengths.

## Roadmap

### 1. One x86 core: `tools/pare_x86_core/`

In progress on another branch, not in this tree yet. One set of instruction semantics, one solver layer (Bitwuzla and Z3), one AnTT runner, one cache, and one way to certify, embed and audit a kernel. The four passes keep their synthesizers and their loop finders.

*Done when* every kernel comes out byte-identical, the existing traps still fail, the shared semantics are tested against the CPU as `codec_opt/model_check.py` does now, and the per-pass copies are deleted.

### 2. A structural contract lifter on `tools/pare_tv/`

`pare_tv` reads IR through `libLLVM`, so it sees values, dominators, natural loops and inductions rather than text. `pare_inline_vec` already runs on it. The lifter turns a loop into an explicit contract:

- the memory it reads and writes, and what is known to be readable, writable and disjoint
- the recurrence it computes, and every exit with its live-out values
- the width, wraparound and `poison` conditions on each input

A kernel states the contract it needs, and a solver proves that the loop provides it. The two sides meet nowhere else.

*Done when* the four text matchers are gone and every reproducer from the audits is a regression test.

### 3. A per-instruction lemma library over `x86-model`

The 250-byte theorem was built from one-step lemmas (`LoopPrelude.antt`, `GlueSteps.antt`), a code runner (`CodeRun.antt`) and an induction for strided loops (`CarryLoop.antt`). Turn those into a library with one lemma per instruction form, and generate the straight-line parts of each proof.

Go in this order, because each step reuses the one before it: borrow and multiply chains (`sbb`, `mulx`, `adox`), then AVX2 byte groups, then `VPCLMULQDQ` folding for CRC-32.

*Done when* a kernel's contract from step 2 is the hypothesis of its theorem, for all lengths, and Tier D is empty.

## Where to look

| Question | File |
|---|---|
| Which compilations go through Pare? | `src/bin/pare-rustc.rs` |
| How is IR tied to an object, and an object swapped? | `scan_units`, `replacements` and `link` in `tools/pare_llvm_driver.py` |
| How is a kernel call checked against LLVM's view? | `src/bin/llvm/loopsynth.rs` |
| What does the lifter start from? | `tools/pare_tv/llvm.py`, `flow.py`, `region.py`, `bv.py`, `solver.py` |
| What exactly does the Tier A theorem say? | [tierA_adx_add_carry_theorem.md](tierA_adx_add_carry_theorem.md) |
| How have the passes been broken before? | [iter 14 audit](fable_iter14_redteam_audit.md), [iter 15 audit](fable_iter15_redteam_audit.md) |

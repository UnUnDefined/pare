# Iter 13 Track 2: memory in the certificates, compile time, and the alignment defect

Branch `feat/iter13-fable-mem-x86opt`, from the merged Iter-12 head `6abc8ad`. Everything
below was measured on this machine (i9-14900K, WSL2 `ml-workstation`, rustc 1.99.0-nightly /
LLVM 23.1) on the six Train-50 crates and their twelve upstream workloads. It continues
`docs/fable_x86opt_report.md` and takes up the limits of its section 2.8 in order.

## Bottom line

1. **Memory-aware certificates exist and are zero-axiom.** `pare-x86opt` now certifies
   rewrites that read and write memory against `x86-model/x86/antt`: for every `CpuModel`,
   every register state of 64-bit user code, every memory, every pattern of faulting
   addresses and both address widths, the two byte sequences end in the same fault or in
   the same live registers and flags, and in either case in **the same memory at every
   address**. Store-to-load forwarding
   and repeated loads on 32- and 64-bit slots are certified. Eight wrong rewrites put to
   AnTT alone are refused. In the six bench builds 25 memory kernels are certified and 23 memory rewrites applied. In the upstream test builds, 53.
2. **They buy nothing on this profile, and the census said so first.** A fifth of all
   executed instructions read memory, 7.3% read the stack. The share that is fully
   redundant is 0.05%, and the share that could be removed is **0.002%** under any sound
   aliasing model (0.013% under an unsound best case). The 23 applied memory rewrites run **504 times in 594 million executed instructions** and remove 228 of them.
3. **The loop that motivated the iteration cannot be helped by rewriting.** The stack
   reloads in `_normalize_attribute` (66% of roxmltree/attributes) are needed: the frame's
   address is taken, each iteration stores through a heap pointer, and the loop head joins
   paths on which callees changed the slot. Iter 12 called them the largest waste in the
   profile and named memory certificates as the way to them. That was wrong, and
   section 1 shows why.
4. **Warm builds are 4.9x faster.** Over the six crates a warm build takes 25.6 s against 124.3 s for Iter 12, re-measured the same hour (3.3x to 7.8x per crate). That is 3.2x a native build where it was 15.7x. A first build with only the shipped certificate store takes 66.8 s. A build with no certificate at all takes 349 s against 436 s, and there the formal checker is 280 s of it, as before.
5. **The alignment defect is fixed.** fdeflate compress went from +0.072% executed
   instructions against its own no-op build to -0.005%. **0 of 12 workloads
   execute more instructions than the no-op arm.** The price is 13 rewrites given up for the filler they would have caused.
6. **A fourth proof strategy certifies 12 of the 77 kernels AnTT refused in
   Iter 12** (`test` after an arithmetic operation, by zero-axiom bitwise laws). That is 14 more rewrites applied, and they carry more than all the memory work: yazi decompress goes from -3.58% to -3.90% against its no-op build, pulldown-cmark from -0.006% and -0.010% to -0.077% and -0.106%.
7. **92 tests pass** (46 before), with 46 new ones for memory, aliasing, escape,
   faults, layout and the caches. `cargo fmt --check`, `cargo clippy -D warnings`, `cargo test --locked` and `pare-fast --verify-all` pass. All 2,125 upstream tests pass under the pass, alone and composed with Pare's other passes, with 0 dirty files in every repo.
8. **Wallclock is flat**, as in Iter 12: median 1.005 against native and 0.999 against roundtrip over 31 paired rounds, 12 of 12 workloads at or above 0.97 and inside their own noise.
9. **Four things in the brief did not hold.** The model has no read/write requests at a
   virtual address (a data access is segmentation, translation and physical byte lists
   with tearing choices), so the memory statement is a 146-line prelude and a checked
   2,161-line lemma library, not 20 lines. The reloads in the hot loop are not
   redundant. Dead stack stores have no sound headroom at all. And a concrete pre-test
   does not reject 99% of failing probes: running both sides on the host refuses 74% of the distinct questions of a cold build before any solver (5,979 of 8,127). The other 2,148 still need the solvers.

---


# Part 1. How much memory-aware rewriting could remove: the census

Before any move was designed, the question from Iter 12 section 2.8 was put to the profile:
how much of what these programs execute is a memory operation whose result is already at
hand? `benchmarks/x86opt_bench.py census` answers it on the native arm's binaries, weighted by
callgrind's per-instruction counts (the same 594M instructions as the evaluation). The
analysis is in `tools/pare_x86opt/census.py`: per function, a forward dataflow of "these
bytes are in that register" facts made by plain stores and loads, the stack pointer's
distance from entry so that a slot keeps one name, a flow-sensitive "has an address in the
frame been taken" bit, and a per-store search for dead stack stores.

It was run under four aliasing models, because the answer depends on what may be assumed:

| model | a store through another pointer | a call |
|---|---|---|
| C | kills every fact not provably disjoint by displacement | kills everything |
| S (sound) | cannot reach a stack slot while no frame address has been taken on any path | kills everything (the callee owns the outgoing-argument area) |
| O | as S | keeps private-frame facts held in callee-saved registers. Not sound. |
| U (ceiling) | never reaches a stack slot, taken or not | keeps them. No machine-code analysis can justify this. |

**Memory traffic is large.** A fifth of all executed instructions read memory and 7.3% read
the stack:

| workload | total Ir | reads memory | reads the stack | plain stack loads | plain stack stores |
|---|---:|---:|---:|---:|---:|
| roxmltree/huge_xml | 74,948,658 | 16.427% | 6.028% | 2.892% | 2.667% |
| roxmltree/attributes_xml | 81,874,117 | 25.126% | 12.856% | 11.631% | 2.483% |
| yazi/deflate_compress | 86,649,508 | 14.389% | 1.276% | 0.563% | 0.610% |
| yazi/deflate_decompress | 6,396,473 | 6.758% | 3.225% | 2.890% | 0.010% |
| fdeflate/fdeflate_compress | 50,614,338 | 14.376% | 2.427% | 1.484% | 1.469% |
| fdeflate/fdeflate_decompress | 8,885,550 | 14.826% | 10.835% | 4.718% | 1.340% |
| image-webp/webp_lossless_upstream | 35,247,382 | 22.685% | 7.734% | 3.619% | 0.683% |
| image-webp/webp_lossy_upstream | 71,525,668 | 20.637% | 8.545% | 3.504% | 1.654% |
| tiny-skia/aa_fill_1024 | 68,917,923 | 23.556% | 9.199% | 4.421% | 4.562% |
| tiny-skia/aa_stroke_1024 | 100,670,075 | 22.742% | 9.041% | 4.649% | 4.629% |
| pulldown-cmark/crdt_render_html | 4,837,878 | 25.260% | 6.873% | 2.805% | 2.936% |
| pulldown-cmark/crdt_parse_all_options | 3,595,734 | 23.683% | 8.639% | 3.691% | 3.580% |
| all | 594,163,304 | 19.916% | 7.316% | 4.260% | 2.511% |

**Almost none of it is redundant.** Share of dynamic instructions, by what a rewrite could do
with them:

| workload | load removable (S) | load becomes a register copy (S) | memory operand becomes a register (S) | from a store / from a load (S) | in the same block (S) | dead stack store (S / O) | removable at the ceiling (U) |
|---|---:|---:|---:|---:|---:|---:|---:|
| roxmltree/huge_xml | 0.000% | 0.039% | 0.000% | 0.039% / 0.000% | 0.000% | 0.000% / 0.000% | 0.000% |
| roxmltree/attributes_xml | 0.003% | 0.007% | 0.000% | 0.007% / 0.003% | 0.000% | 0.000% / 0.000% | 0.003% |
| yazi/deflate_compress | 0.000% | 0.000% | 0.000% | 0.000% / 0.000% | 0.000% | 0.000% / 0.000% | 0.000% |
| yazi/deflate_decompress | 0.000% | 0.000% | 0.000% | 0.000% / 0.000% | 0.000% | 0.000% / 0.000% | 0.000% |
| fdeflate/fdeflate_compress | 0.001% | 0.000% | 0.069% | 0.001% / 0.069% | 0.000% | 0.000% / 0.000% | 0.002% |
| fdeflate/fdeflate_decompress | 0.000% | 0.003% | 0.001% | 0.001% / 0.003% | 0.000% | 0.000% / 0.000% | 0.000% |
| image-webp/webp_lossless_upstream | 0.000% | 0.018% | 0.011% | 0.000% / 0.029% | 0.000% | 0.000% / 0.000% | 0.000% |
| image-webp/webp_lossy_upstream | 0.011% | 0.040% | 0.001% | 0.040% / 0.012% | 0.000% | 0.000% / 0.000% | 0.098% |
| tiny-skia/aa_fill_1024 | 0.000% | 0.106% | 0.010% | 0.104% / 0.012% | 0.000% | 0.000% / 0.094% | 0.000% |
| tiny-skia/aa_stroke_1024 | 0.000% | 0.109% | 0.001% | 0.102% / 0.008% | 0.000% | 0.000% / 0.083% | 0.000% |
| pulldown-cmark/crdt_render_html | 0.013% | 0.030% | 0.000% | 0.012% / 0.031% | 0.000% | 0.000% / 0.000% | 0.013% |
| pulldown-cmark/crdt_parse_all_options | 0.024% | 0.042% | 0.000% | 0.018% / 0.048% | 0.000% | 0.000% / 0.000% | 0.024% |
| all | 0.002% | 0.043% | 0.008% | 0.040% / 0.013% | 0.000% | 0.000% / 0.025% | 0.013% |

Read across the bottom row:

- **Instructions that could disappear: 0.002%** under the sound model, 0.013% at the
  unsound ceiling. That is the whole instruction-count headroom of store-to-load
  forwarding, redundant loads and repeated loads together.
- **Loads that could become register copies: 0.043%.** No instruction goes away. A load
  uop becomes a move.
- **Memory operands that could become register operands: 0.008%**, of which 0.069% of
  fdeflate compress is one `xor (%r10,%r9),%rax` in `match_length`.
- **Dead stack stores: none** that a sound analysis can call dead. 0.025% if calls are
  assumed not to read the frame, which machine code cannot show.
- **Load folding: 0.000%.** LLVM's instruction selection already folds single-use loads.
- **Nothing is block-local.** Every fact with dynamic weight is made in another basic
  block than the one that could use it.

**The loop that motivated this iteration is not reachable.** Iter 12 called the stack
reloads in `_normalize_attribute` (66% of roxmltree/attributes) "the largest waste in the
profile". The census says they are not waste that a machine-code rewrite can remove, under
any of the four models, the ceiling included (0.003%). The loop, with counts:

```
loop:  movq 0x38(%rsp),%rbp        # 1.82M   reload the stream position
       movq 0x40(%rsp),%rsi        # 1.82M   reload the end
       cmpq %rsi,%rbp ; jae
       movq 0x28(%rsp),%rax        # 1.82M   reload the text length
       cmpq %rax,%rbp ; jae
       movq 0x20(%rsp),%rcx        # 1.82M   reload the text pointer
       movzbl (%rcx,%rbp),%ebx ; cmpl $0x26,%ebx ; jne
       ...
       incq %rbp ; movq %rbp,0x38(%rsp)          # 1.76M   store the position back
       ...
       movq 8(%r12),%rax ; movb %bl,(%rax,%r14)  # 1.76M   Vec::push: a store through a heap pointer
       incq %r14 ; movq %r14,0x10(%r12) ; movq 0x18(%rsp),%r14 ; jmp loop
```

Two independent facts keep the reloads necessary. The frame's address has been taken (the
stream lives on the stack and is passed by reference), and every iteration stores a byte
through an unrelated pointer, so no sound analysis of machine code may assume the slot
survives. And the loop head joins paths on which callees advanced the stream, so even with
perfect alias knowledge the value in `%rbp` is the slot's on one path only: the reload is
partially redundant, not redundant. Removing it is register allocation across a loop with
path duplication, not a rewrite of what is there. LLVM had the same information and made
the same choice.

**Verdict of the census, before building anything:** memory-aware certificates are needed
for the pass to say anything about a fifth of what programs execute, and they are now
built (Part 2). They do not buy speed on `-O3` code. The fully redundant memory operations
LLVM leaves are 0.05% of dynamic instructions and removing them all would remove 0.002%.

---

# Part 2. Memory in the certificates

## 2.1 What a memory access is in the model

Not a read or a write at an address. `mov 8(%rsp),%rax` under `Instr.dispatch` is:

1. the effective address from the registers, then segmentation: in 64-bit mode a
   canonical-address check that raises #SS or #GP, with a retry path that translates the
   first byte so that its own page fault wins; LASS and address tagging if enabled;
2. an alignment check that faults if `CR0.AM`, `EFLAGS.AC` and ring 3 all hold;
3. `Req.translate` per page (two for an access that crosses one, in an order a `Choice`
   decides), answered with a physical address, a page fault or "unmodelled";
4. a decision whether the access tears (not inside an aligned 8 bytes: a `Choice`), and
   if so how it is cut and in which order the pieces go;
5. `Req.load` of a list of physical byte addresses, or `Req.store` of bytes with theirs.

On fully symbolic registers the term for one load does not normalize in 2 GB: every mode
bit is a branch. The brief's "20 to 30 lines of prelude" assumed step 5 alone.

## 2.2 The statement

`tools/pare_x86opt/memory/Prelude.antt`, 146 lines, is everything a memory certificate's
statement is written in:

- **`World`**: two functions from an address to an optional page-fault cause, `rd` and
  `wr`. A read faults where `rd` says so, a write where `rd` or `wr` does. So what can be
  written can be read, and nothing else is assumed about which addresses fault.
- **`flat`**: translation is the identity on addresses where it does not fault.
- **`run w cs a k m`**: answers a tree's requests. `translate` by `flat`, `load` by the
  model's own `Contents-read m`, `store` by its `Contents-write m`. An undefined result is
  taken from the theorem's parameters exactly as in Iter 12. Every other processor choice
  is answered "no". Any other request (a locked update, a fence, a port) ends the run as
  stuck: outside what is covered.
- **`Out`**: a run ends `done registers memory` or `halt exit memory`.
- **`user la57 r`**: `r` with thirteen fields fixed to what 64-bit user code runs under:
  a 64-bit code segment, ring 3, protected mode, long mode active, `CR0.AM` set, `AC` and
  `VM` clear, no linear-address masking or separation; `la57` is a parameter.

A certificate for `mov %rbx,0x28(%rsp) ; mov 0x28(%rsp),%rsi` = `... ; mov %rbx,%rsi`:

```
cert : (la57 : Bool) (w : World) (aP aQ : Nat → Nat → Nat → Nat) (c : CpuModel) (r : Regs) (m : Contents)
    → Bits.toNat (ea r.gpr (some rsp) none (40 # 64)) % 8 ≡ 0
    → seen (vP r) (after (exec w [] (aP 0) p0.0 5 c (user la57 r) m) (λ s1 n1. exec w [] (aP 1) p1.0 5 c s1 n1))
      ≡ seen (vQ r) (after (exec w [] (aQ 0) q0.0 5 c (user la57 r) m) (λ s1 n1. exec w [] (aQ 1) q1.0 3 c s1 n1))
```

In words: the bytes decode, under the model's decoder, to some instructions. For both
address widths, every pattern of faulting addresses, every `CpuModel`, every register state
taken as user code and **every memory**, if the slot is aligned to its size, then the two
sequences end the same way. Either both stop with the same fault and the same memory, or
both complete with RIP exactly past each sequence, every live register and flag equal,
R16 to R31 and the rest of the architectural state equal, and **the same final memory at
every address**.

Faults are proved, not assumed away. The proof splits on canonicity (with the model's
first-byte retry) and on what `rd` and `wr` answer. A rewrite that drops a load is
certified only because the theorem shows the dropped load cannot fault where an earlier
access to the same bytes did not.

## 2.3 How it is proved

`refl` cannot do it: the tree branches on the address. `grind_qf` on the unfolded goal
stops at its step limit. What works is a library, `memory/lemmas.py` (the generator of
the module `Mem`, 159 declarations, 2,161 lines of AnTT, all checked, none trusted):

- the model's three doors to memory (`locateMem`, `load`, `store`) stay shut, and closed
  forms are proved for them once, generic in registers, base, index, scale, displacement
  and instruction length, for both stack and data segments: `exec_load{64,32}`,
  `exec_store{64,32,16,8}`, `exec_storeimm{64,32,16,8}`, each of the shape "under the
  alignment premise, `exec` of this move is an access check around a finished state";
- an algebra of those access checks: `after_acc`, `seen_acc`, `acc_acc` (the same access
  again changes nothing), `write_read` (a read of what was just written cannot fault);
- `read_write_{64,32,16,8}`: reading what was written gives it back, which rests on the
  model's own zero-axiom `Contents-read_write_place`.

A certificate (`memory/kernel.py`) is then three declarations whose text depends only on
the bytes, the decoded operands and the live set: decode proofs, a tuple of register
claims by `refl` or `omega`, and a chain of lemma applications per side. It checks in 0.25
to 0.6 s. The library and eleven kernels check from source with `--no-cache` in 2.1 s,
exit 0, no axiom, no hole.

## 2.4 What is certified, and what is not

| kernel | example | checks |
|---|---|---|
| repeated load, same register | `mov 8(%rsp),%rax ; mov 8(%rsp),%rax` = `mov 8(%rsp),%rax` | yes |
| repeated load, other register | `... ; mov 8(%rsp),%rcx` = `... ; mov %rax,%rcx` | yes |
| store then load | `mov %rax,8(%rsp) ; mov 8(%rsp),%rcx` = `... ; mov %rax,%rcx` | yes |
| store then load, same register | `mov %rax,8(%rsp) ; mov 8(%rsp),%rax` = `mov %rax,8(%rsp)` | yes |
| 32-bit slots, `%rbp` and indexed addresses, three loads of one slot | | yes |
| memory operand of `add`, `cmp`, `test` | `add 8(%rsp),%rcx` = `add %rax,%rcx` | **no lemma** |
| 8- and 16-bit loads, `movzx`/`movsx` loads | | **no lemma** |
| dead store elimination | | **not attempted** (no sound headroom, Part 1) |
| a store to another slot between the two | | by the engine and the solvers, not in the theorem |

Negative controls, each put to AnTT with the same template and each refused: a wrong
offset, a wrong register, a 32-bit store forwarded to a 64-bit load, a one-byte store into
the slot between store and load, two stores swapped, a live store dropped, a load dropped
with no earlier access to its slot, a repeated load whose base register the first load
overwrote.

## 2.5 What is trusted for a memory rewrite

Everything in Iter 12 section 1.4, and:

1. **The statement**: `Prelude.antt` and the theorem. In particular `run` is my account of
   how the rest of the machine answers one thread, not the model's `Step`.
2. **One sequential memory.** A load returns what this instruction stream last stored, or
   what was there. No other agent writes in between. This is data-race freedom, which
   Rust guarantees and LLVM assumes for every non-atomic access.
3. **Flat, stable translation.** Addresses are memory addresses: no two mappings of one
   page inside the window, no change of mappings inside it. Faults are arbitrary per
   address, except that writable implies readable (true of x86 paging, of protection keys
   and of EPT).
4. **User mode.** The thirteen fields of `user`. `AC` clear is the one a program could
   change: with it set, LLVM's own unaligned accesses already fault.
5. **Accesses are made whole and in order.** Processor choices about tearing, reordering
   and repeated translation are answered "no". For an access inside an aligned 8 bytes
   the model asks none of them, so nothing is lost there. For any other access the theorem
   covers one resolution, which is why the next item is a premise.
6. **Alignment of the slot**, the theorem's premise, discharged by the engine only for
   stack slots: the stack pointer is a multiple of eight at function entry (System V
   AMD64 ABI 3.2.2), tracked through `push`, `pop` and constant adjustments, and unknown
   after anything else. A slot at another pointer is never certified.
7. **The frame between the two instructions of a kernel**, which is the engine's dataflow:
   - **exact byte intervals**: a store to the same base, index and scale kills the fact
     iff the displacement intervals meet (`movb $0,10(%rsp)` kills `8(%rsp)/8`);
   - **any store through another pointer kills it**, unless the slot lies in the
     function's own frame (below the stack pointer at entry) and no address in the frame
     has been taken on any path to the use (`lea d(%rsp)`, a copy of `%rsp`, `push %rsp`).
     Then the solvers prove the window under the explicit premise that the two do not
     overlap. That premise is the engine's, and rests on the source language: a pointer
     into a dead frame is not dereferenced;
   - **a call, a return, any instruction without semantics, a locked or string
     instruction, a fence**: nothing survives;
   - **the stack pointer**: a slot is named by its distance from the stack pointer at
     entry, so a `push` renames it and is seen as the store it is. A move by a
     non-constant forgets everything. A slot more than 128 bytes below the stack pointer
     at any point in between is taken as volatile (a signal's frame);
   - **a function with an indirect jump** has entries the text does not show: nothing is
     known at any of its labels;
   - **control**: facts flow through a block and past a conditional branch not taken
     into a block with no other entry. They never cross a label.
8. **Volatile and atomic accesses.** Machine code does not mark them. The driver reads
   the unit's IR and turns the memory move off in every function whose IR has a
   `volatile` or `atomic` access, an `atomicrmw`, `cmpxchg`, `fence` or inline assembly,
   and in every function it cannot find in the IR.
9. **No new access.** The solvers' side refuses any rewrite whose accesses are not a
   subsequence of the original's, at addresses equal by construction, same kind and
   width, and any dropped access that is not covered by an earlier kept one (a load
   after a store or a load of the same bytes). A store is never dropped for being
   "the value already there": reading a page does not show it can be written.

Both solvers still prove every window, now with memory: a byte-level store list over an
initial memory whose bytes are constants made consistent by Ackermann constraints, since
the solver front end takes bit vectors only.

## 2.6 Code

| path | lines | role |
|---|---:|---|
| `tools/pare_x86opt/isa.py` | 161 | the `FormalISA` contract; `Info` now carries memory accesses, moves, stack-pointer deltas, jump reach |
| `tools/pare_x86opt/engine.py` | 1,148 | target-independent: frame analysis, `source`/`reloads` (the memory move), layout pins, filler judgement, kept verdicts |
| `tools/pare_x86opt/x86.py` | 595 | x86-64 backend: facts, `reload`/`operand`/`shape`, memory proofs, certificate batching |
| `tools/pare_x86opt/x86sem.py` | 650 | bit-vector semantics, now with stores and a byte-level memory |
| `tools/pare_x86opt/x86mem.py` | 149 | new: memory cells of an instruction, stack-pointer deltas, frame-address taking |
| `tools/pare_x86opt/x86native.py` | 227 | new: running register-only sequences on the host (tests, and the prefilter) |
| `tools/pare_x86opt/memo.py` | 109 | new: content-addressed tables kept between builds, salted by the semantics |
| `tools/pare_x86opt/antt.py` | 575 | theorem generation: the `bits` strategy, memory certificates, verdict-less batches |
| `tools/pare_x86opt/memory/Prelude.antt` | 146 | new: the memory statement's vocabulary (trusted) |
| `tools/pare_x86opt/memory/lemmas.py` | 716 | new: generator of the lemma module `Mem` (checked, not trusted) |
| `tools/pare_x86opt/memory/kernel.py` | 375 | new: the per-certificate theorem and proof |
| `tools/pare_x86opt/census.py` | 537 | new: the memory census over a linked binary and a callgrind profile |
| `tools/pare_x86opt/asmfile.py` | 132 | assembly as editable lines; partial parsing, fast escaping |
| `tools/pare_x86opt/driver.py` | 176 | build integration: IR guard for volatile/atomic/asm, kept tables, unit capture |
| `tools/pare_x86opt/store.py` | 80 | certificate store; one instance per process |
| `tools/pare_x86opt/uica.py` | 66 | cost oracle; predictions kept between builds |
| `tools/pare_x86opt/elfobj.py` | 129 | ELF reader (unchanged) |
| `tools/pare_x86opt_cli.py` | 52 | run on one IR unit (unchanged) |
| `tools/pare_x86opt_certs.py` | 47 | maintain the committed store; `replace` |
| `tools/test_pare_x86opt.py` | 1,229 | 92 tests |
| `benchmarks/x86opt_bench.py` | 508 | four-arm harness; new `census` subcommand |
| `certs/x86opt_certs.json` | | 416 accepted certificates, 72 refusals |

No crate or function name appears in `tools/pare_x86opt/`. The bench harness names the
Train-50 crates it measures, as a benchmark must.

---


# Part 3. Compile time

## 3.1 Where the time went

Profiling the Iter-12 pass on real units found three costs, none of them the formal checker:

| cost | cause | fix |
|---|---|---|
| "analysis", 3 to 9 s per crate | facts about an instruction were recomputed in every build by running the bit-vector semantics symbolically: 2 ms per distinct instruction, 6,000 to 20,000 of them per crate | kept on disk by the instruction's bytes; and computed with one symbolic run instead of two, asking only about locations the decoder says are written |
| solvers, 4 to 23 s per crate | 12,600 questions per six crates that both solvers answer "they differ" | (a) both verdicts kept on disk; (b) before the solvers, both sides are run on this processor from six states |
| the rest | a relocation lookup that was quadratic in the function, a character-by-character escape of the assembly, three parses of every unit's text, a table lookup that resolved the home directory on every miss, a second pass over functions the first pass had not changed | removed |

**What is kept between builds** (`tools/pare_x86opt/memo.py`). A table is named by what it
holds and by a salt: a digest of `x86.py`, `x86sem.py`, `x86mem.py`, `x86native.py`,
`isa.py`, the solver front end, and the versions of iced, Z3 and Bitwuzla. Change one byte
of any and the table is a new, empty file, so no verdict outlives the semantics that gave
it. Within a table the key is the exact bytes of both sides and the live set (for memory
questions also the aliasing premises). Kept: per-instruction facts, solver verdicts, uiCA
predictions. `PARE_X86OPT_SMT_CACHE=refuted` keeps only refusals, so that every applied
rewrite is proved by both solvers in the build that applies it; `off` keeps none;
`PARE_X86OPT_MEMO=0` keeps nothing at all.

None of this changes what an applied rewrite rests on. The solvers were never in its
trusted base. It still needs its certificate from the formal model, by the same exact
bytes, and the certificate store was already trusted to be intact.

**The execution prefilter** (`tools/pare_x86opt/x86native.py`). A candidate's two sides
are assembled into a stub and run on the host from six register and flag states (corners
and random values). A difference in a live register or flag refuses the candidate; no
difference sends it on to both solvers and to AnTT as before. It can lose a rewrite and
cannot admit one. Only sequences of modelled instructions that store nothing and leave the
stack pointer alone are run, and only if the host has every CPU feature they use. A load
is not made from wherever its registers point: its memory operand is re-encoded to read a
private slot, the k-th load of either side the k-th slot, which is the solvers' own
convention. On the 457 Iter-12 certificate records it refuses none of what the solvers
prove.

## 3.2 Measured

Whole `cargo build --release` of the bench binary and its crate, seconds, same machine,
Iter 12 re-measured from a pristine export of commit `6abc8ad` in the same session. "Cold"
has no certificate and nothing kept. "Shipped" starts from the committed certificate store
and nothing else. "Warm" is a rebuild into a fresh target directory with everything kept.

| crate | native | Iter 12 cold | Iter 13 cold | Iter 13 shipped | Iter 12 warm | Iter 13 warm | warm speedup | warm over native |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| roxmltree | 0.97 | 29.9 | 28.7 | 5.0 | 9.1 | 2.75 | **3.3x** | 2.8x |
| yazi | 0.57 | 55.0 | 24.3 | 4.5 | 11.0 | 2.31 | **4.7x** | 4.1x |
| fdeflate | 0.73 | 69.4 | 70.6 | 7.6 | 17.2 | 3.01 | **5.7x** | 4.1x |
| image-webp | 1.52 | 106.3 | 77.5 | 12.8 | 35.0 | 4.50 | **7.8x** | 3.0x |
| tiny-skia | 2.37 | 89.0 | 78.8 | 18.2 | 25.5 | 6.41 | **4.0x** | 2.7x |
| pulldown-cmark | 1.77 | 86.5 | 69.5 | 18.8 | 26.5 | 6.57 | **4.0x** | 3.7x |
| all six | 7.93 | 436.1 | 349.3 | 66.8 | 124.3 | 25.55 | **4.9x** | 3.2x |

Inside the pass, summed over the six crates (seconds):

| build | analyse | encode | prove | cost | certify | assemble_validate | total | other (llc, parsing) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Iter 12 cold | 37.4 | 1.3 | 75.7 | 23.3 | 276.9 | 2.9 | 424.3 | 6.9 |
| Iter 13 cold | 12.4 | 0.9 | 8.9 | 18.3 | 280.3 | 2.6 | 338.0 | 14.5 |
| Iter 13 from the shipped store | 12.5 | 1.1 | 8.8 | 17.8 | 0.1 | 2.4 | 56.0 | 13.3 |
| Iter 12 warm | 30.5 | 1.1 | 58.3 | 17.4 | 0.0 | 2.5 | 115.1 | 5.4 |
| Iter 13 warm | 5.3 | 0.9 | 0.7 | 0.4 | 0.1 | 2.3 | 15.0 | 5.3 |

What moved, and what did not:

- **Warm: 4.9x.** The solvers go from 58.3 s to 0.7 s, instruction facts and analysis from 30.5 s to
  5.3 s, uiCA from 17.4 s to 0.4 s (Iter 12 kept none of its predictions between builds).
- **What a warm build still costs** is about 3.2x native: 5.3 s of analysis in Python over 164,262
  instructions, 5.3 s of a second code generation and parsing, 2.3 s of assembling and validating.
- **Cold: 1.25x.** The solvers go from 75.7 s to 8.9 s and analysis from 37.4 s to 12.4 s. The formal
  checker does not move: 280 s against 277 s. It now also checks 25 memory kernels and a fourth
  strategy, and it is no longer sent what cannot hold (a load in a register certificate, a
  conditional move).
- **An intermediate version was slower cold, and I measured it before I understood it:** 636 s of
  AnTT. Teaching the decoder's dialect about CMOV (section 4.3) let 14 windows through to
  evaluation, where each exhausts the checker's stack and takes the other theorems of its run
  down with it. Such windows are now refused without asking, and a theorem that leaves a run
  without a verdict is asked again by itself.
- **The Iter-12 report said 82 s of AnTT for a cold build of the six crates. Re-measured today it
  is 277 s.** I do not know what changed on this machine (the checker's own cache directory is
  the likely suspect). Both columns above are today's.
- The first `cargo build` in a new bench project stalls about 10 s whatever the arm. The native
  arm is built first and takes it.

---

# Part 4. Layout: the alignment defect, and bitwise certificates

## 4.1 What went wrong in Iter 12

fdeflate compress executed 37,218 more instructions than the build it came from. A rewrite
shortened code in a cold block of `GreedyParser::compress`; the hot loop head after it is
`.p2align 4` and is entered by falling through; the assembler then needed filler in front
of the label, and that filler ran 38,968 times. The cost gate prices one basic block with
uiCA and cannot see this.

## 4.2 The fix

Two mechanisms in `engine.py`, both checked on the assembled result, not predicted:

1. **Put the layout back where that is free** (`pin_layout`). After every instruction
   that control never falls out of (a jump, a return), an `.org` moves back to the offset
   the original had there, over `0xCC` bytes that never run. Everything behind such a gap
   keeps its address, its alignment and its filler exactly. Iter 12 did this only at the
   end of the function. A gap is skipped if a short jump across it would then no longer
   reach (`stretched`), and if the assembler still refuses, the unit is assembled again
   with only the end pinned.
2. **Judge what still moves** (`added_filler`). The stretch from a rewrite to the next
   gap shifts. After assembly the filler instructions in front of each alignment
   directive are counted again and compared with the original. More filler than before,
   on a path that falls into the label, is accepted only if the block that falls into it
   lost at least as many instructions (it runs at least as often as the filler). Otherwise
   the rewrites of that stretch are given up and the unit is assembled again.

A rewrite that makes code longer is no longer taken at all: the layout is kept by filling,
not by moving.

**Result.** 311 pins at unreachable gaps over the six crates, 13 rewrites given up for filler (8
reassemblies), 0 units failing validation. fdeflate compress executes 50,611,736 instructions
against 50,614,310 for its no-op build: **-0.005% where Iter 12 had +0.072%**. Both rewrites in
`GreedyParser::compress` that caused the regression are kept: the pin behind the next jump puts the
loop head back where it was. No workload executes more instructions than its no-op build (5.3).

**What the assembler taught me on the way.** An `.org` in the middle of a function interacts with
jump relaxation. LLVM lays code out with every jump in its short form and widens those that do not
reach. Before a pin the code therefore sits earlier than it finally will; a pinned target does not;
so a short jump across the pin that would reach in the end is widened for good, and the code then
runs past the pin. The first version lost its pins in 24 of 49 units this way. `stretched` now leaves
room for what the jumps ahead may still grow. 3 units still fall back to the Iter-12 layout (one
of them by a single byte that I have not explained).

## 4.3 Bitwise identities in certificates

Iter 12 refused 77 distinct kernels (165 sites) that both solvers proved. Two changes:

- **A fourth strategy, `bits`**: `simp` with nine zero-axiom laws from the library that
  ships with the checker (`bit_and_self`, `bit_or_self`, `bit_xor_self` and the zero
  laws), on top of the width lemmas. It certifies `test x,x` after `dec`, `add`, `sub`,
  `xor` and `and` on 32- and 64-bit registers, and extensions of a known zero.
- **CMOV in the decoder's dialect.** The model's baseline dialect has no CMOV; 14 kernels
  failed in the decode proof. They decode now and cannot be certified all the same, for a
  deeper reason: the model's tree for a conditional move branches on a flag, which
  evaluation does not follow. Such a window is refused without asking the checker.
  Splitting the theorem on the flags a window reads would open this family. Not done.

**Result.** Put to AnTT again, 12 of the 77 kernels are certified by `bits`. In the builds: 11 new
`bits` certificates, 34 redundancy rewrites applied where there were 20, and 125 proved rewrites
refused where there were 165. The store now holds 416 accepted certificates and 72 refusals (64
redundancy kernels, 3 forwarding, 5 memory).

Their dynamic effect is larger than that of the whole memory work. yazi decompress goes from -3.58%
to -3.90% against its no-op build (one `test` after a subtraction in `inflate`), pulldown-cmark from
-0.006% and -0.010% to -0.077% and -0.106%.

# Part 5. Tests and evaluation

## 5.1 Tests and traps

`tools/test_pare_x86opt.py`: **92 tests, all pass** (46 in Iter 12). New in this
iteration, by what they attack:

| class | tests | what must hold |
|---|---:|---|
| `MemorySolverTraps` | 8 | with memory modelled: a load reads what was stored and only that; a one-byte or misplaced store in between kills forwarding (five overlaps refused, four disjoint ones proved); another pointer may alias unless assumed apart from outside; stores are never dropped, reordered, added or narrowed; no access is added, moved or widened; a load that nothing covers stays even if its value is dead; a store of "what is there already" stays |
| `MemoryFormalModel` | 4 | six kernels certified with `axioms: none`; eight wrong rewrites refused by AnTT alone (wrong offset, wrong register, width mismatch, overlapping store, swapped stores, dropped live store, dropped uncovered load, overwritten base register); no certificate without the alignment premise or without a lemma for the form; the theorem's text quantifies over faults and memory and names its premise |
| `MemoryEngineTraps` | 18 | the address-taken slot (three ways of taking it, and taken on another path through a loop); the private frame, and that a slot above the entry stack pointer is not private; partial overlap; unknown pointers; calls; `push`, `pop`, `sub` and non-constant moves of the stack pointer; below the red zone; a clobbered register or address; width mismatches; labels and indirect jumps; `xchg`, fences, string and vector stores, `syscall`, a locked instruction; volatile, atomic and inline-assembly functions by their IR; a backend that suggests a new load or a wrong register; an unaligned slot proved and not certified; end to end with memory certificates |
| `LayoutTraps` | 5 | filler on a running path declines the rewrite; filler paid for by the block that runs it is accepted; an unreachable gap absorbs the change byte for byte; a short jump at the edge of its reach keeps the gap unpinned; a rewrite that makes code longer is not taken |
| `KeptBetweenBuilds` | 5 | kept verdicts give the same result and ask no solver; another semantics digest starts from nothing; `refuted` re-proves proofs, `off` keeps nothing; a table is its name and its salt; instruction facts survive the round trip, certain kills included |
| `ExecutionPrefilter` | 4 | a difference is found; loads read private slots (every register random: a real load would fault at once); what cannot be run safely is not run; nothing both solvers prove is ever refused |
| `FormalModel` (extended) | +2 | the `bits` strategy certifies what Iter 12 refused and still refuses a wrong rewrite; CMOV decodes and the window is still refused |

Two Iter-12 tests changed meaning and say so: "loads and stores are never removed" now
holds for the four register moves, and for the memory move with the one exception it is
certified for (a repeated load); "stack and red-zone code is left alone" likewise.

Repository gates, all run on the final code: `cargo fmt --check` pass, `cargo clippy --locked
--all-targets -- -D warnings` pass, `cargo test --locked` pass (10 tests), `./target/release/pare-fast
--verify-all` verifies all 85 existing certificates, `tools/test_pare_x86opt.py` 92 of 92 in 148 s
including the recheck of all 416 committed certificates in AnTT. I did not re-run the other Python
suites: no file outside this pass changed.

## 5.2 What the pass did (six crates, cold)

| | roxmltree | yazi | fdeflate | image-webp | tiny-skia | pulldown-cmark | all |
|---|---:|---:|---:|---:|---:|---:|---:|
| codegen units | 4 | 2 | 7 | 9 | 16 | 11 | 49 |
| assembly round trip identical | 4 | 2 | 7 | 9 | 16 | 11 | 49 |
| functions | 165 | 54 | 112 | 167 | 556 | 427 | 1,481 |
| functions analysed | 147 | 54 | 112 | 167 | 556 | 427 | 1,463 |
| functions with volatile, atomic or asm memory | 3 | 0 | 0 | 0 | 9 | 10 | 22 |
| instructions | 12,265 | 11,114 | 18,263 | 23,861 | 51,980 | 46,779 | 164,262 |
| candidates proposed | 1,103 | 1,354 | 1,599 | 2,284 | 2,699 | 4,677 | 13,716 |
| refused by execution, before any solver | 578 | 625 | 693 | 879 | 1,223 | 1,981 | 5,979 |
| solver questions asked | 179 | 174 | 229 | 326 | 500 | 740 | 2,148 |
| proved by Bitwuzla + Z3 | 33 | 49 | 92 | 214 | 162 | 147 | 697 |
| rejected by uiCA | 2 | 2 | 13 | 44 | 3 | 21 | 85 |
| certified by AnTT | 28 | 47 | 57 | 148 | 122 | 85 | 487 |
| proved, not certifiable, not applied | 3 | 0 | 22 | 22 | 37 | 41 | 125 |
| given up for alignment filler | 5 | 2 | 2 | 4 | 0 | 0 | 13 |
| certified and applied | 23 | 45 | 54 | 136 | 122 | 85 | 465 |
| layout pins at unreachable gaps | 38 | 35 | 41 | 70 | 55 | 72 | 311 |

| move | candidates | proved by both solvers | certified | applied | refused by AnTT |
|---|---:|---:|---:|---:|---:|
| dead | 103 | 103 | 103 | 103 | 0 |
| redundant | 12,928 | 170 | 34 | 34 | 111 |
| forward | 18 | 6 | 2 | 2 | 4 |
| fuse | 620 | 371 | 312 | 303 | 0 |
| reload | 47 | 47 | 36 | 23 | 10 |
| all | 13,716 | 697 | 487 | 465 | 125 |

703 obligations. New certificates in a cold build: 286 by `omega`, 94 by `refl`, 11 by `bits`, 25
by the memory library; 72 refusals. Notes:

- Candidates are fewer than in Iter 12 (17,492) because the second pass over a unit now looks only
  at functions the first pass changed.
- 22 functions have a volatile or atomic access or inline assembly in their IR. The memory move is
  off there. 18 functions are not analysed at all (lock-prefixed instructions), as in Iter 12.
- `reload`: 47 proposed, all 47 proved by both solvers, 36 certified, 10 refused by the formal
  model (no lemma for the instruction form, or no alignment premise), 1 priced out by uiCA. 23
  are applied; the other 13 lose their place to a rewrite with a larger gain or to the filler rule.
- No rewrite needed the premise that a pointer store does not reach a private frame: the count of
  assumed-apart pairs is 0 in the bench builds. The mechanism is exercised by the tests only.
- 3 of 49 units fell back from gap pins to pinning the function ends.

## 5.3 Dynamic instructions

callgrind `Ir` on the timed region, two iterations after warm-up, every arm rebuilt from the same
sources. `*`: measured with `-C target-feature=-gfni,-avxvnni` on every arm, as in Iter 12.

| workload | native | noop | roundtrip | x86opt | vs native | vs noop | Iter 12 vs its noop |
|---|---:|---:|---:|---:|---:|---:|---:|
| roxmltree/huge_xml * | 74,948,658 | 74,948,658 | 74,948,658 | 74,947,468 | -0.002% | -0.002% | -0.002% |
| roxmltree/attributes_xml * | 81,874,117 | 81,874,117 | 81,874,117 | 81,832,415 | -0.051% | -0.051% | -0.051% |
| yazi/deflate_compress | 86,649,436 | 86,649,436 | 86,649,508 | 84,603,290 | -2.361% | -2.361% | -2.361% |
| yazi/deflate_decompress | 6,396,473 | 6,405,495 | 6,405,495 | 6,155,915 | -3.761% | -3.896% | -3.579% |
| fdeflate/fdeflate_compress * | 50,614,310 | 50,614,310 | 50,614,338 | 50,611,736 | -0.005% | -0.005% | +0.072% |
| fdeflate/fdeflate_decompress * | 8,885,550 | 8,885,550 | 8,885,550 | 8,768,978 | -1.312% | -1.312% | -1.312% |
| image-webp/webp_lossless * | 35,247,378 | 35,353,096 | 35,357,744 | 35,305,494 | +0.165% | -0.135% | -0.134% |
| image-webp/webp_lossy * | 71,520,616 | 71,544,822 | 71,542,329 | 71,345,670 | -0.245% | -0.278% | -0.271% |
| tiny-skia/aa_fill_1024 | 68,918,043 | 68,918,043 | 68,918,043 | 68,587,013 | -0.480% | -0.480% | -0.480% |
| tiny-skia/aa_stroke_1024 | 100,670,147 | 100,670,147 | 100,670,147 | 99,665,785 | -0.998% | -0.998% | -0.998% |
| pulldown-cmark/render_html | 4,837,878 | 4,837,878 | 4,837,916 | 4,834,160 | -0.077% | -0.077% | -0.006% |
| pulldown-cmark/parse_all_options | 3,595,734 | 3,595,734 | 3,595,820 | 3,591,926 | -0.106% | -0.106% | -0.010% |
| all workloads | 594,158,340 | 594,297,286 | 594,299,665 | 590,249,850 | -0.658% | -0.681% | -0.669% |

- **No workload executes more instructions than its no-op build.** Iter 12 had one.
- Over all 594M instructions: -0.681% against no-op (Iter 12: -0.669%), -0.658% against native.
- The no-op arm is still not native on three workloads (+0.141%, +0.300%, +0.034%). That is Pare's
  IR mode, not this pass, and it is why webp lossless reads +0.165% against native while the
  pass removed instructions there.
- Where the change from Iter 12 comes from: the alignment fix (fdeflate compress), the `bits`
  strategy (yazi decompress, pulldown-cmark). The memory move: 228 instructions in all.

## 5.4 uiCA

uiCA (Rocket Lake model, the newest it has) on the enclosing block of every applied rewrite, as a
loop body, before and after. This is the cost gate's own measurement, summed.

| move | rewrites | uiCA RKL cycles per pass over their blocks, before | after | change |
|---|---:|---:|---:|---:|
| dead | 103 | 82.3 | 69.0 | -16.2% |
| redundant | 34 | 27.4 | 22.6 | -17.4% |
| forward | 2 | 4.0 | 4.0 | +0.0% |
| fuse | 303 | 2310.5 | 2212.7 | -4.2% |
| reload | 23 | 109.1 | 104.6 | -4.1% |
| all | 465 | 2533.2 | 2412.9 | -4.8% |

| crate | rewrites | before | after | change |
|---|---:|---:|---:|---:|
| roxmltree | 23 | 29.3 | 25.0 | -14.7% |
| yazi | 45 | 114.8 | 104.2 | -9.2% |
| fdeflate | 54 | 363.5 | 347.4 | -4.4% |
| image-webp | 136 | 1739.5 | 1684.5 | -3.2% |
| tiny-skia | 122 | 145.4 | 122.1 | -16.1% |
| pulldown-cmark | 85 | 140.8 | 129.7 | -7.9% |

Of the hot loops in the Iter-12 table, `find_match` (4 rewrites), `fill_path_impl` (84), `deflate`
(13) and `GreedyParser::compress` (6) are rewritten exactly as before, so their predictions there
stand (10.55 to 7.86 cycles per iteration for `find_match`, 15.93 to 16.0 for `fill_path_impl`).
`inflate` gains one rewrite (19 to 20), `Decompressor::read` loses one to the filler rule (12 to 11).
The memory rewrites are predicted to save 4.1% of the cycles of the blocks they are in. Those blocks
run 504 times.

## 5.5 Wallclock

`taskset -c 0`, 31 order-balanced rounds, median of paired ratios, above 1 is faster than the
baseline. Before starting I checked for another wallclock benchmark on the machine: there was
none (two single-threaded unit-test jobs of other tracks were running, load average 2.2).

| workload | native us | x86opt us | x86opt vs native (IQR) | x86opt vs roundtrip (IQR) | noop vs native (IQR) |
|---|---:|---:|---:|---:|---:|
| roxmltree/huge_xml | 2,132.6 | 2,120.8 | 1.003 (0.038) | 1.001 (0.035) | 0.999 (0.035) |
| roxmltree/attributes_xml | 1,877.5 | 1,894.3 | 0.992 (0.029) | 0.998 (0.042) | 0.990 (0.045) |
| yazi/deflate_compress | 2,971.2 | 2,969.3 | 1.001 (0.015) | 1.006 (0.011) | 0.999 (0.019) |
| yazi/deflate_decompress | 128.4 | 127.9 | 1.007 (0.049) | 1.003 (0.069) | 0.992 (0.056) |
| fdeflate/fdeflate_compress | 1,294.9 | 1,286.0 | 1.009 (0.035) | 0.999 (0.024) | 0.997 (0.030) |
| fdeflate/fdeflate_decompress | 200.6 | 198.7 | 1.012 (0.054) | 1.005 (0.055) | 1.007 (0.056) |
| image-webp/webp_lossless | 980.6 | 978.7 | 0.999 (0.021) | 0.998 (0.023) | 1.000 (0.019) |
| image-webp/webp_lossy | 2,631.9 | 2,612.9 | 1.010 (0.011) | 1.002 (0.013) | 1.006 (0.016) |
| tiny-skia/aa_fill_1024 | 1,969.2 | 1,979.4 | 1.000 (0.049) | 0.996 (0.043) | 0.997 (0.048) |
| tiny-skia/aa_stroke_1024 | 2,915.2 | 2,937.3 | 0.990 (0.033) | 0.999 (0.031) | 1.000 (0.046) |
| pulldown-cmark/render_html | 131.9 | 130.4 | 1.012 (0.032) | 0.993 (0.037) | 1.012 (0.034) |
| pulldown-cmark/parse_all_options | 102.2 | 98.6 | 1.024 (0.060) | 1.000 (0.046) | 1.022 (0.026) |
| median | | | **1.005** | **0.999** | 0.999 |

12 of 12 at or above 0.97 against native and against roundtrip. Every ratio is inside its own
interquartile range of 1.0, and the no-op arm, which changes nothing, moves as much as the pass
does. **There is no wallclock effect to report**, as in Iter 12.

## 5.6 Upstream test suites

`cargo test --release` in each upstream repo under `RUSTC_WRAPPER=pare-rustc PARE_ENABLE=1
PARE_MODE=ir PARE_CRATES=<crate> PARE_STRICT=1 PARE_X86OPT=1`, `RUSTFLAGS=-C target-cpu=native`,
target directory outside the repo, built from nothing with the final code. "Alone" adds
`PARE_SIMD=0 PARE_BCE=0`; "composed" leaves Pare's other passes on.

| crate | tests passed | failed | rewrites in the test build (alone / composed) | of which memory | units declined | dirty files |
|---|---:|---:|---:|---:|---:|---:|
| roxmltree | 347 | 0 | 46 / 48 | 0 / 0 | 0 / 0 | 0 |
| yazi | 16 | 0 | 104 / 105 | 2 / 2 | 0 / 0 | 0 |
| fdeflate | 18 | 0 | 108 / 112 | 6 / 6 | 0 / 0 | 0 |
| image-webp | 67 | 0 | 413 / 415 | 45 / 47 | 0 / 0 | 0 |
| tiny-skia | 219 | 0 | 140 / 138 | 0 / 0 | 0 / 0 | 0 |
| pulldown-cmark | 1,458 | 0 | 0 / 0 | 0 / 0 | 3 / 3 | 0 |
| all | 2,125 | 0 | | | | 0 |

- The test builds apply more rewrites than the bench builds, 53 and 55 memory rewrites among them,
  so the suites of yazi, fdeflate and image-webp do run code with certified memory rewrites in it.
- **pulldown-cmark's suite passes and does not exercise the pass**, as in Iter 12: all three units of
  its test build are declined (two that LLVM cannot re-read, one that fails the identity gate).
- **One composed run failed, and not in this pass.** The first composed build of roxmltree died
  with SIGSEGV inside Bitwuzla, called by Pare's BCE pass (`tools/pare_bce.py` through
  `tools/pare_tv/solver.py`, neither of them mine). It is intermittent: it reproduced once in 8
  builds with `PARE_X86OPT=0`, so it does not need this pass, and once in 3 with it. The rerun
  passed and is what the table shows. I did not touch it. It deserves a look: this pass calls the
  same solver front end, although I have never seen it crash there.

# Part 6. Limits, stated plainly

- **Memory rewrites do nothing measurable here.** 23 certified memory rewrites are applied in the bench builds. The instructions they changed run 504 times in 594,297,286 (0.0001%), and 228 executions disappear. The census said so before
  the move was written. The capability is real and the theorems are real; the headroom is
  not there in `-O3` code.
- **The reach of the memory move is a straight path.** Facts flow through a block and past
  conditional branches that were not taken. Every fact with dynamic weight in the census
  comes from another block across a join. Using those needs the dataflow alone to carry
  the frame (the solvers prove straight-line windows only), which I did not want to trust
  for a gain of 0.04% of loads turned into copies.
- **Partial redundancy is out of reach of any rewrite of what is there.** The reloads that
  dominate `_normalize_attribute` are needed on some path. Removing them is register
  allocation and path duplication with alias knowledge that machine code does not carry.
- **Memory certificates cover plain 32- and 64-bit moves on aligned slots.** No lemma yet
  for a memory operand of an arithmetic instruction, for 8- and 16-bit loads, for
  `movzx`/`movsx` loads, or for write-write absorption. Of 47 memory rewrites both solvers proved, 10 are refused for that.
- **The alignment premise is discharged only for stack slots**, from the ABI. A slot at
  any other pointer is never certified. Page-crossing, line-crossing and torn accesses are
  outside every memory theorem here.
- **The theorem's machine is one thread on flat memory.** It is my account of how the rest
  of the machine answers (146 lines), not the model's `Step`, and nothing relates the two
  formally. The model's own x86-user layer says the same of itself.
- **Still refused by AnTT:** 125 proved rewrites (72 distinct kernels), down from 165 (77). Most are redundancy windows with a load in
  their context, which a register certificate cannot contain, and conditional moves,
  whose tree branches on a flag. Splitting on the flags a window reads would open the
  second family; certifying "first and last instruction plus a frame" would open the
  first. Neither is done.
- **The execution prefilter answers only part of the questions.** It refuses 5,979 of the 8,127 distinct questions of a cold build (74%). The other 2,148 go to the solvers: sequences that agree on six states, that write the stack pointer, or whose two sides load differently. The brief expected 99%.
- **Cold compile time is the formal checker's.** 280 s of a 349 s cold build of the six crates is AnTT, as much as in Iter 12 (277 s). Shipping the certificate store removes it (66.8 s). What remains then is uiCA (18 s), first-time instruction facts (12 s) and the solvers (9 s).
- **A warm build still costs about 3x native.** What is left is a second code generation
  (printing assembly), two or three assemblies, and Python over every instruction. A
  per-unit result cache would remove it for unchanged units; I did not build one.
- **uiCA has no model of this CPU.** As in Iter 12, every cycle prediction is Rocket Lake.
- **Wallclock does not move**, as in Iter 12, and for the same reason.

# 7. Where the environment differed from the brief, and what I touched

- **The model has no `read`/`write` requests at a virtual address.** A data access is
  segmentation, alignment checking, translation per page and physical loads or stores of
  byte lists with tearing choices (section 2.1). The memory statement is therefore not 20
  to 30 lines of prelude: it is a 146-line prelude and a 2,161-line lemma library.
- **The lemma library and the kernel template were developed by a fork of this session**
  (same model, my context, a scratch project under `target/`). I integrated them, and
  every claim about them in this report was re-run through the tool's own path
  (`antt.certify_memory`) by the test suite.
- **Iter 12 was re-measured**, not quoted, for compile time: from `git archive` of commit
  `6abc8ad` into `target/`, with an empty certificate store for "cold".
- **The machine was busy.** Another track's build sweep kept the load average between 8
  and 22 during the compile-time measurements. Both iterations were measured in the same
  window, one after the other. The final tables were measured after it ended, at a load average of 2 to 5.
- **The first `cargo build` in a fresh bench project stalls about 10 s** whatever the arm.
  The native arm is built first and takes it; no pass time includes it.
- **The solver front end (`tools/pare_tv/solver.py`, not mine, untouched) takes bit
  vectors only.** Memory is therefore modelled without arrays or function symbols.
- **valgrind 3.22, uiCA's newest model (Rocket Lake), the missing `llvm-mc`**: as in
  Iter 12. Three crates are measured for `Ir` with GFNI and AVX-VNNI off on every arm.
- **Split hygiene.** Only Train-50 crates were built, run or read. One disclosure: a plain
  `ls` of `/home/micah/work/pare-ood` (not recursive) printed the names of its entries,
  among them the validation and sealed directories. Nothing inside any of them was
  listed, read or built.
- **Files.** Everything is inside the owned set. New files, all under
  `tools/pare_x86opt/`: `memo.py`, `x86mem.py`, `x86native.py`, `census.py`,
  `memory/Prelude.antt`, `memory/lemmas.py`, `memory/kernel.py`, `memory/__init__.py`.
  Nothing under `tools/pare_x86_loopsynth`, `src/bin`, `tools/pare_llvm_driver.py` or
  the other worktrees was touched. Scratch, build and bench directories are under this
  worktree's ignored `target/`. All six upstream repos report 0 dirty files.

# 8. Reproducing

```
cargo build --release --locked
python3 tools/test_pare_x86opt.py                          # 92 tests
python3 benchmarks/x86opt_bench.py build  --arms native,noop,roundtrip,x86opt
python3 benchmarks/x86opt_bench.py ir     --arms native,noop,roundtrip,x86opt --out ir.json
python3 benchmarks/x86opt_bench.py census --out census.json   # needs `ir` for the native arm
python3 benchmarks/x86opt_bench.py wall   --arms native,noop,roundtrip,x86opt --rounds 31 --out wall.json
python3 benchmarks/x86opt_bench.py status                  # upstream repos must be clean
python3 tools/pare_x86opt_certs.py summary
```

The bench harness clears every `PARE_*` variable. Switches for an arm go through
`PARE_BENCH_X86OPT_ENV="PARE_SIMD=0 PARE_BCE=0 PARE_CACHE=..."`.

| variable | default | meaning |
|---|---|---|
| `PARE_X86OPT_MOVES` | all five | `dead,redundant,forward,fuse,reload` |
| `PARE_X86OPT_SMT_CACHE` | `all` | `refuted`: only refusals are kept between builds. `off`: none |
| `PARE_X86OPT_MEMO` | `1` | `0`: nothing is kept between builds but certificates |
| `PARE_X86OPT_PREFILTER` | `1` | `0`: no execution before the solvers |
| `PARE_X86OPT_COMMITTED` | `1` | `0`: ignore the shipped certificate store |
| `PARE_X86OPT_KEEP` | unset | a directory to keep each unit's IR in, for `pare_x86opt_cli.py` |


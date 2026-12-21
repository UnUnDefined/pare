# Iter 12: pare-x86opt, a proof-carrying machine-code optimizer over the formal x86 model

Branch `feat/iter12-fable-x86opt`. All numbers below were measured on this machine
(i9-14900K, WSL2 `ml-workstation`, rustc 1.99.0-nightly / LLVM 23.1) on Train-50 crates only.

## Bottom line

1. **Do I agree with the thesis? Yes on direction, no on what it buys.** Before this
   iteration nothing Pare emitted had ever been checked against Anthropic's x86 model. The
   existing "dual-AnTT" certificates are about Rattle kernels, and the translation validator
   reasons about LLVM IR. Putting the formal ISA into a compilation pass is the right next
   step and is now real. It does not move wallclock on mature `-O3 -C target-cpu=native`
   code, and the measurements say why.
2. **It is built and wired in.** `PARE_X86OPT=1` runs a machine-code pass after Pare's IR
   passes. A rewrite is applied only if Bitwuzla and Z3 both refute a difference on the live-out
   state, AnTT accepts a universally quantified, zero-axiom theorem about the exact bytes
   against `x86-model/x86/antt`, uiCA predicts no loss, and the reassembled object differs
   from the original in that function's bytes and nowhere else.
3. **Measured on 6 crates, 12 upstream workloads:** 435 certified rewrites applied.
   Dynamic instructions (callgrind) change by -3.44% to +0.17% against native, -0.65% over
   all 594M measured instructions. Against a no-op arm that isolates the pass, the range is
   -3.58% to +0.07%. Wallclock is flat: 0.990x to 1.017x against native, every workload
   inside its own noise, 12 of 12 at or above 0.97 against both native and roundtrip.
4. **49 of 49 codegen units round-trip through assembly byte-identically**, so a unit the
   pass leaves alone keeps rustc's own object. Upstream test suites: see section 2.6.
5. **What it cost and where it stops.** Compile time is 10 to 37 s per crate with a warm
   certificate cache against 1 to 3 s native. AnTT certifies removal of dead work, repeated
   work, forwarded copies and linear address arithmetic. It cannot decide bitwise identities,
   so 165 rewrites that both solvers proved were refused and not applied.
6. **Four things in the brief did not hold on this machine** (no valgrind, no Raptor Lake
   model in uiCA, no `llvm-mc`, no `train50_harvest`). Section 3 lists them and what I did.

---

# Part 1. Verdict

## 1.1 Do I agree?

The thesis is that Pare should use the formalization of x86 to the fullest extent
reasonable inside a compilation pass, built so other formal ISAs plug into the same engine.

**What is right about it, and is now demonstrated.**

- The formal model can be the judge of real compiler output at build time. AnTT checks the
  whole 250K-line x86 model cold in about 4 s on this machine and a certificate for one
  rewrite in 0.2 to 0.6 s. That is fast enough to sit in a build, with a cache in front.
- The theorems are strong. Each one says: these exact bytes decode, under the model's own
  decoder, to some instruction; for every `CpuModel`, every register state and every way
  the processor may resolve its undefined results, both sequences run to completion without
  touching memory, RIP ends exactly past each, every live register and flag agrees, and the
  rest of the architectural state (vector, mask, x87, segment, system, hidden registers) is
  equal. No axioms, no sampling.
- The model taught the pass things a hand-written SMT encoding would have papered over. It
  represents an undefined flag as a request to the machine (is this result free, and if so
  what is it), so a certificate must quantify over both answers. The pass had to take that
  seriously, and the solver layer now mirrors it.
- The contract is ISA-neutral. The engine sees instructions only through `FormalISA`
  (decode, use/def facts, prove, certify, cost). Nothing in it knows x86.

**Where the ceiling is.** LLVM 23 at `-O3` with the native CPU leaves very little that a
semantics-preserving machine-code rewrite can remove. Measured over 344.6M dynamic
instructions in 12 workloads before I wrote any rewrite rule:

| headroom class | share of dynamic instructions |
|---|---:|
| instructions that can simply disappear (dead compares, copies, repeats) | 0.30% |
| `lea` plus `add`/`sub`/`inc`/`dec` foldable into one `lea` | 0.51% |
| pattern present but no single-instruction form exists | 1.39% |
| everything else | 97.8% |

The pass realizes 0.65% of all instructions, which is most of the first two rows. My Round 2
forecast for proof-carrying rewrites was a median of 1.00x to 1.02x. This iteration gives no
reason to revise it.

**So what is the formal ISA for, if not speed at `-O3`?**

1. Trust. Pare's claim is proof-carrying compilation. Until now the proofs stopped at IR or
   at a separate assembly logic. They now reach the bytes that ship, against the vendor-grade
   model.
2. A judge for search. Where Pare has found 2x to 8x (the scan kernels of Iter 4 to 8) it was
   by synthesizing new code, not by trimming LLVM's. A superoptimizer or kernel synthesizer
   needs exactly this: a fast, sound, cached verdict on candidate machine code. The engine
   here is that verdict with a deliberately modest search in front of it.
3. Catching the compiler. The same machinery can validate LLVM's own instruction selection
   for chosen functions. Not built here.

## 1.2 Dynamic reality

Measured by the bench harness in `benchmarks/x86opt_bench.py`: callgrind on the timed region
only, native arm, two iterations after warm-up. `Ir` is deterministic (two runs agree
exactly on 11 workloads and differ by 23 of 71.5M on the twelfth).

Where the instructions go:

| workload | total Ir | in the crate's own rlib | bench CGUs | libc mem* | malloc |
|---|---:|---:|---:|---:|---:|
| roxmltree/attributes_xml | 81,874,013 | 87.6% | 0.2% | 1.5% | 7.8% |
| roxmltree/huge_xml | 74,948,626 | 85.7% | 1.2% | 3.4% | 0.5% |
| yazi/deflate_compress | 86,649,500 | 98.9% | 0.0% | 1.1% | 0.0% |
| yazi/deflate_decompress | 6,396,473 | 72.1% | 0.0% | 27.9% | 0.0% |
| fdeflate/fdeflate_compress | 50,614,374 | 96.9% | 0.0% | 2.2% | 0.1% |
| fdeflate/fdeflate_decompress | 8,885,550 | 75.2% | 0.0% | 20.1% | 0.1% |
| image-webp/webp_lossless | 35,247,290 | 30.9% | 65.5% | 2.4% | 1.1% |
| image-webp/webp_lossy | 71,525,165 | 62.7% | 34.5% | 2.6% | 0.2% |
| tiny-skia/aa_fill_1024 | 68,917,923 | 91.8% | 0.3% | 7.9% | 0.0% |
| tiny-skia/aa_stroke_1024 | 100,670,075 | 91.9% | 0.2% | 6.4% | 0.0% |
| pulldown-cmark/parse | 3,595,756 | 84.2% | 3.2% | 6.5% | 0.3% |
| pulldown-cmark/render_html | 4,837,852 | 58.4% | 30.6% | 6.3% | 0.2% |

Two structural limits are visible before any rewriting. libc `memset` is 20 to 28% of both
decompressors. And image-webp's generic decoder is instantiated in the consumer's codegen
units, so a third to two thirds of its instructions are outside `PARE_CRATES=image_webp`.

Hottest loops, as LLVM emitted them (uiCA numbers are for Rocket Lake, see section 3):

| # | workload | function | % of workload Ir | loop insns | mean trip | uiCA c/iter | uiCA bottleneck |
|---:|---|---|---:|---:|---:|---:|---|
| 1 | roxmltree attributes | `_normalize_attribute` | 66.0 | 137 (29 hot) | 267 | 4.5 | uop issue, ports |
| 2 | fdeflate decompress | `Decompressor::read` | 61.9 | 419 | 4.0 | outer loop | |
| 3 | fdeflate compress | `GreedyParser::compress` | 49.7 | 16 | 40 | 2.99 | uop issue |
| 4 | webp lossless | `decode_image_stream` | 44.2 | 624 | 16446 | has a call | |
| 5 | yazi compress | `find_match` | 38.2 | 51 | 5.3 | 10.55 | mixed |
| 7 | yazi decompress | `inflate` copy step | 34.0 | 19 | 2.6 | 3.43 | mixed |
| 8 | yazi compress | `deflate` | 33.7 | 39 | 40 | 6.94 | uop issue |
| 9 | webp lossy | `read_with_tree` | 22.7 | 29 | 2.2 | 16.92 | dependencies (14.0) |
| 10 | roxmltree huge | `consume_qname` | 22.1 | 34 | 15 | 4.03 | uop issue |
| 11 | pulldown parse | `parse_line` scan | 21.5 | 6 hot | 226 | 1.44 | mixed |
| 13 | tiny-skia stroke | `fill_path_impl` | 19.0 | 305 | 33 | 15.93 | dependencies / issue |

What is in them:

```
# 7  yazi inflate, 16-byte copy step: 14 of 19 instructions are bounds-check arithmetic
lea (%rdi,%rdx),%rax ; cmp $-17,%rax ; ja ..
lea (%rdi,%rdx),%rax ; add $0x10,%rax ; cmp %r12,%rax ; ja ..      # same lea again, then add
lea (%rbx,%rdx),%rax ; lea (%rbx,%rdx),%rsi ; add $0x10,%rsi
vmovdqu (%r10,%rdx),%xmm0 ; vmovdqu %xmm0,(%r8,%rdx) ; add $0x10,%rdx ; cmp %rbp,%rdx ; jb

# 13 tiny-skia fill_path_impl: the second compare is dead, three times per iteration
cmp $2,%ecx ; je 1f ; cmp $1,%ecx ; lea 4(%r12),%rsi ; 1: mov 0x60(%rsp),%edi ; cmp %edi,0x18(%rsi)

# 3  fdeflate hash update: a loop-invariant 64-bit constant rebuilt every iteration
... movabs $0x3779B185EBCA87,%r10 ; imul %r10,%rsi ; shr $0x28,%rsi ...
```

Dynamic weight of each rewrite class the brief proposed (share of all 344.6M instructions):

| class | static sites | dynamic share | where it peaks |
|---|---:|---:|---|
| dead `test`/`cmp`, flags overwritten in block | 104 | 0.194% | tiny-skia stroke 0.89% |
| `lea` + add/sub into one `lea`, flags dead | 1748 | 0.514% | yazi decompress 3.58% |
| `lea` recomputing a value a register already holds | 18 | 0.019% | yazi decompress 1.79% |
| `mov` + add/sub/inc/dec into `lea`, flags dead | 197 | 0.033% | webp lossy 0.16% |
| copy-propagatable `mov` | 316 | 0.019% | tiny-skia fill 0.07% |
| `test r,r` after an ALU op whose flags would do | 57 | 0.005% | yazi decompress 0.32% |
| redundant zero-extension, same register | 30 | 0.024% | tiny-skia fill 0.09% |
| `xor r,r ... test r,r ; jcc` constant-flag branch | 21 | 0.001% | |
| `mov` + shift by `%cl` into `shlx`/`shrx`/`sarx` | 48 | 0.000% | LLVM already emits BMI2 |
| `shr $k` + `and $mask` (bextr needs a control register) | 170 | 0.012% | |
| `mov` + shift by immediate (no three-operand form) | 4106 | 0.410% | not rewritable |

Several examples in the brief have no dynamic weight. The `xor ; test ; je` branch runs
0.001% of the time. `mov`+`%cl` shifts are exactly zero because LLVM already uses BMI2.

## 1.3 Category A and Category B

**Category A, real ISA-level wins LLVM leaves:** dead compares (an artifact of three-way
switch lowering) and `lea` arithmetic split in two, mostly around bounds checks. Together
0.8% of dynamic instructions, concentrated in yazi and fdeflate. The split `lea` is not an
oversight: LLVM's tuning for this CPU treats a three-component `lea` as slow, which is true
on the E-cores. Folding it reverses a deliberate choice and needs a cost model to defend it.

**Category B, where machine-code rewriting does not reach:**

- Dependency-bound decoders (webp's arithmetic decoder at 14 cycles of loop-carried latency,
  `fill_path_impl`). Removing instructions does not shorten the chain. uiCA agrees: deleting
  three dead compares from `fill_path_impl` changes its prediction from 15.93 to 16.0.
- Memory and mispredictions in `find_match` and the parsers, which uiCA does not model.
- Stack reloads and `Vec::push` bookkeeping: 12 of the 29 hot instructions per byte in
  `_normalize_attribute` touch memory, and that loop is 66% of its workload. This is the
  largest waste in the profile, and it needs memory in the certificates (section 2.8).
- Redundancy at join points (`consume_qname`), loop-invariant constants (fdeflate, 3.1% of
  its workload), `memset`, the allocator.

## 1.4 Architecture

```
rustc ──▶ final per-CGU bitcode ──▶ Pare IR passes (SIMD, BCE; unchanged)
                                         │  IR for the unit
                                         ▼
                         pare-llvm asm-ll   (rustc's own llc, same flags, -filetype=asm)
                                         │  assembly text
                                         ▼
     ┌──────────────── pare-x86opt (tools/pare_x86opt) ────────────────┐
     │ assemble untouched text ─▶ must equal the build's object,        │
     │                             section for section, or decline      │
     │ bind lines to decoded bytes ─▶ CFG ─▶ liveness                    │
     │ moves: dead, redundant, forward, fuse   (discovery, untrusted)   │
     │ 1 feature gate   2 no new reads   3 Bitwuzla + Z3 UNSAT          │
     │ 4 uiCA: no loss  5 AnTT certificate per obligation (cached)      │
     │ edit lines in place, pad function to its old size                │
     │ assemble ─▶ 6 validate: other sections identical, touched        │
     │              functions decode to exactly the proved bytes        │
     └──────────────────────────────────────────────────────────────────┘
                                         │  object, or nothing
                                         ▼
                              archive member / link input
```

**Where it runs, and why there.** On the assembly that rustc's own `llc` prints for the
unit's final IR. The toolchain ships no `llvm-mc`, so the edited text goes back through the
same `llc` as module-level assembly (`module asm` lines in an otherwise empty module). One
binary, one set of flags, both directions. Assembly text keeps labels, CFI, relocations and
jump tables symbolic, which a binary rewriter would have to reconstruct.

**Byte-exact identity.** Before anything is rewritten, the untouched assembly is assembled
and compared with the object the build was going to use (rustc's own, or the one compiled
from Pare-rewritten IR): every section's bytes and relocations, and the symbol table. If
they differ the unit is declined. On these six crates 49 of 49 units pass. A rewritten
function is padded back to its original size after its last instruction, so afterwards the
only section that differs is that function's text. Even `.eh_frame` is unchanged.

**How the formal model certifies a rewrite.** For `cmp $1,%ecx` followed by an instruction
that rewrites all flags, the generated module is, in essence:

```
unfoldable p0 : (i : Instr) × (decodeBytes (baseline Mode.long64 []) [ 0x83 # 8, 0xF9 # 8, 0x01 # 8 ] ≡ some i)
unfolding X86.Proofs.Unfold.all
p0 = (_, refl)                                  -- the model's decoder says what these bytes are

cert : (aP aQ : Nat → Nat → Nat → Nat) (c : CpuModel) (r : Regs)
    → (t u : Regs)
      × ((step [] (aP 0) p0.0 3 c r) ≡ ret t)   -- runs to completion, asks the machine nothing
      × ((ret r) ≡ ret u)
      × (t.rip ≡ r.rip + 3 # 64) × (u.rip ≡ r.rip)
      × (Table.get t.gpr rax ≡ Table.get u.gpr rax) × ...   -- every live register, by name
      × (rest t ≡ rest u)                       -- vector, mask, x87, segments, system, hidden
unfolding X86.Proofs.Unfold.all resolve rest step p0
cert aP aQ c r = (_, _, refl, refl, refl, refl, refl, ..., refl)
```

`step` is the model's `Instr.dispatch` with RIP advanced, and `resolve` answers the model's
`choice` and `any` requests (how a processor resolves an undefined result) from parameters
of the theorem, so the statement holds for every resolution. Where an instruction has
undefined results the theorem has one clause per choice. Three proof strategies are tried:

| strategy | what it is | what it decides | certificates |
|---|---|---|---:|
| `refl` | AnTT evaluates the model on symbolic state; both sides must be definitionally equal | dead work, repeated work | 93 |
| `simp` | the same after rewriting by 56 width lemmas (`x mod 2^a mod 2^b`, also under sums), each proved by `omega` | forwarded copies | 1 |
| `omega` | each register equality is reduced to an equation over naturals and given to AnTT's linear-arithmetic procedure | folding additions into address arithmetic | 285 |

A rewrite that spans many instructions is certified as small kernels. Forwarding a copy over
60 unrelated instructions is one two-instruction theorem per use (`copy; use(dst)` equals
`copy; use(src)` on every state the copy can leave) plus one that the copy is then dead. The
frame between them (nothing in between writes either register) is the engine's dataflow, and
both solvers also prove the whole window.

**What is trusted.**

1. AnTT's kernel, its native-number extension, and the integrity of its cache directory.
   The x86 model itself, and its claim (tested, not proved) that hardware behaves as it says.
2. The statement: about 25 lines of prelude plus the generated theorem. A sequence is the
   composition of `Instr.dispatch`, not the model's full fetch cycle, so interrupts, single
   stepping and faults on instruction fetch are outside it. The decoder runs in the
   `baseline long64` dialect with the features the instructions need.
3. The engine's dataflow: CFG recovery from assembly text, liveness, the frame condition for
   forwarded copies, and the rule that context never crosses a label. Kill sets for modelled
   instructions come from the semantics, not from the decoder (section 2.5). For the rest,
   iced-x86's use/def facts.
4. No ABI assumption by default: status flags and every register are live at every call,
   return, indirect jump and jump out of the function. `PARE_X86OPT_ABI_FLAGS=dead` opts in
   to the System V rule for flags.
5. LLVM's assembler, for unwind tables only. What it emitted is decoded again and compared
   with the proved bytes, exactly, so it is not trusted for the instructions.

The solvers and the hand-written bit-vector semantics are **not** in the trusted base of an
applied rewrite. They are the fast filter and a second opinion. That semantics is also
tested against this processor on 148 instruction forms (section 2.4).

**Amortization.** Certificates are keyed by the exact bytes on both sides, the live-out set
and the features. `certs/x86opt_certs.json` ships 380 accepted and 77 refused records from
these six crates, and a per-user cache takes new ones. A refusal is tied to the set of proof
strategies that tried, so adding a strategy retries it. A cache hit skips AnTT, never the
solvers. With a warm cache AnTT costs zero seconds in all six builds.

**Other ISAs.** `FormalISA` is the whole contract: `decode`, `info` (uses, defs, certain
kills, barriers), `copy_of` / `substitute` / `fuse` / `redundancy_hint` for discovery,
`prove`, `certify`, `cost`, `same`. `backend_for_triple` routes by target and is exported
beside the existing leaf backends as `pare_isa.machine_optimizer_for_triple`. An AArch64 or
RISC-V backend needs a decoder, a bit-vector semantics for its subset, and a `certify` over
its Sail model. That last part does not exist yet: Sail has no AnTT port here, so it would be
Isla or a Sail-generated prover target. I did not build it and do not claim it.

---

# Part 2. What was built and what it measured

## 2.1 Code

| path | lines | role |
|---|---:|---|
| `tools/pare_x86opt/isa.py` | 140 | the `FormalISA` contract, `Info`, `Candidate`, `Certificate` |
| `tools/pare_x86opt/engine.py` | 730 | target-independent: bind, CFG, liveness, moves, the six gates, validation |
| `tools/pare_x86opt/asmfile.py` | 120 | llc's assembly as editable lines; `module asm` wrapping |
| `tools/pare_x86opt/elfobj.py` | 129 | ELF64 reader for section, symbol and relocation comparison |
| `tools/pare_x86opt/x86.py` | 439 | x86-64 backend: iced-x86 facts, rewrite primitives, feature gating |
| `tools/pare_x86opt/x86sem.py` | 517 | bit-vector semantics of the general-purpose subset |
| `tools/pare_x86opt/antt.py` | 387 | theorem generation and checking against `x86-model/x86/antt` |
| `tools/pare_x86opt/uica.py`, `store.py`, `driver.py` | 247 | cost oracle, certificate store, build integration |
| `tools/pare_x86opt_cli.py`, `tools/pare_x86opt_certs.py` | 98 | run on one IR unit; maintain the committed store |
| `tools/test_pare_x86opt.py` | 707 | 46 tests |
| `benchmarks/x86opt_bench.py` | 483 | three-arm (plus no-op) build, callgrind and wallclock harness |
| `src/bin/pare-llvm.rs`, `src/bin/llvm/api.rs` | +30 -8 | `asm-ll`: assembly with the exact flags `compile-ll` uses |
| `tools/pare_llvm_driver.py` | +56 -16 | `PARE_X86OPT=1`, `PARE_SIMD=0`, original-object access for the identity gate |
| `certs/x86opt_certs.json` | | 380 accepted certificates, 77 refusals |

No crate or function name appears in Pare. The benchmark harness names the Train-50 crates
it measures, as a benchmark must.

The four moves are general and all discovery is untrusted:

- **dead**: an instruction none of whose results is live.
- **redundant**: an instruction that changes nothing live given up to six instructions that
  certainly ran before it, including across a conditional branch that was not taken into a
  block with no other entry. The solvers find the smallest context that still proves it.
- **forward**: read a copy's source at every later use of its destination, drop the copy.
- **fuse**: `mov`+`add` into `lea`, `lea`+constant into `lea`, `mov`+shift by `%cl` into a
  BMI2 shift, `mov`+rotate into `rorx`. New instructions take their bytes from LLVM's own
  assembler before they are proved.

## 2.2 Switches

| variable | default | meaning |
|---|---|---|
| `PARE_X86OPT` | `0` | `1` enables the pass (needs `PARE_MODE=ir`) |
| `PARE_X86OPT_CERT` | `antt` | `antt`: apply only certified rewrites. `audit`, `smt`: measurement only |
| `PARE_X86OPT_ABI_FLAGS` | `live` | `dead`: status flags do not survive a call or return |
| `PARE_X86OPT_COST` | `uica` | `off` disables the cost gate |
| `PARE_X86OPT_MOVES` | all four | comma-separated subset |
| `PARE_X86OPT_ROUNDS` | `2` | passes over a unit |
| `PARE_X86OPT_UARCH` | `RKL` | uiCA microarchitecture |
| `PARE_SIMD` | `1` | `0` leaves the IR alone, to measure a later pass by itself |

It composes with SIMD, BCE and LTO because it runs on whatever IR those leave and compares
against whatever object the build would otherwise use.

## 2.3 Audit of what the pass did (six crates, cold certificate cache)

| | roxmltree | yazi | fdeflate | image-webp | tiny-skia | pulldown-cmark | all |
|---|---:|---:|---:|---:|---:|---:|---:|
| codegen units | 4 | 2 | 7 | 9 | 16 | 11 | 49 |
| assembly round trip identical | 4 | 2 | 7 | 9 | 16 | 11 | 49 |
| functions | 165 | 54 | 112 | 167 | 556 | 427 | 1,481 |
| functions analysed | 147 | 54 | 112 | 167 | 556 | 427 | 1,463 |
| basic blocks | 2,972 | 2,304 | 3,549 | 3,551 | 9,264 | 11,620 | 33,260 |
| loops (back edges) | 449 | 280 | 525 | 547 | 826 | 1,646 | 4,273 |
| instructions | 12,265 | 11,114 | 18,263 | 23,861 | 51,980 | 46,779 | 164,262 |
| candidates proposed | 1,462 | 1,587 | 1,920 | 2,554 | 3,872 | 6,097 | 17,492 |
| proved by Bitwuzla + Z3 | 35 | 50 | 83 | 187 | 172 | 165 | 692 |
| rejected by uiCA | 2 | 2 | 13 | 44 | 3 | 28 | 92 |
| accepted by uiCA | 33 | 48 | 70 | 143 | 169 | 137 | 600 |
| certified by AnTT and applied | 26 | 44 | 49 | 122 | 119 | 75 | 435 |
| proved, not certifiable, not applied | 7 | 4 | 21 | 21 | 50 | 62 | 165 |
| functions padded to keep their size | 12 | 11 | 18 | 35 | 29 | 33 | 138 |

| move | candidates | proved by both solvers | certified and applied | refused by AnTT |
|---|---:|---:|---:|---:|
| dead | 103 | 103 | 103 | 0 |
| redundant | 16,686 | 214 | 20 | 163 |
| forward | 22 | 4 | 2 | 2 |
| fuse | 681 | 371 | 310 | 0 |
| all | 17,492 | 692 | 435 | 165 |

696 obligations in all: 379 new certificates (93 by `refl`, 1 by `simp`, 285 by `omega`),
76 refusals, the rest repeats served from the cache within the run. The 18 functions not
analysed contain `lock`-prefixed instructions, which the line-to-bytes binder declines.

What was applied, by shape:

```
cmpl $1,%ecx                                       =>  (nothing)                 dead, refl
movq %r8,%r14 ; cmpq %r8,%r11 ; movq %r8,%r14       =>  drop the second copy      redundant, refl
movq %r13,%rcx ; testq %rcx,%rcx                    =>  testq %r13,%r13           forward, simp + refl
leaq (%rbx,%rbp),%rax ; addq $0x10,%rax             =>  leaq 0x10(%rbx,%rbp),%rax fuse, omega
leaq (%r9,%rdx),%rbx ; decq %rbx                    =>  leaq -1(%r9,%rdx),%rbx    fuse, omega
movq %rbp,%rsi ; addq %r13,%rsi                     =>  leaq (%rbp,%r13),%rsi     fuse, omega
```

## 2.4 Tests and traps

`tools/test_pare_x86opt.py`: **46 tests, all pass**, in about 25 s without the certificate
recheck and 3 minutes with it.

- **Semantics against the processor.** 148 instruction forms, 60 random and corner
  states each, executed natively through a small stub and compared with the bit-vector
  semantics: every register, and every flag the semantics calls defined (over 40,000 flag
  checks). An undefined flag is never predicted.
- **Solver traps** (45 refusals): each of the six status flags live blocks `add` to `lea`
  and blocks deleting a compare; an undefined flag equals nothing, not even itself; 32-bit
  writes zero-extend and 8/16-bit writes do not; shift by `%cl` keeps flags on a zero count,
  so it is not `shlx`; counts are masked by operand size; a 32-bit copy cannot be forwarded
  into a 64-bit use; wrong constants and scales; loads may not be dropped, added, narrowed
  or merged; carry chains may not be reordered; `inc` is not `add $1` when CF is live.
- **Formal-model traps** (15 refusals put to AnTT alone): the same wrong rewrites, plus two
  that are true and proved by both solvers but bitwise (`and ; test`, `xor ; test`), which
  must be refused and not assumed, plus a load, which the model answers by asking the
  machine so the theorem's `ret` cannot hold.
- **Engine traps** (22 tests): flags live at return unless opted in; every register live at
  calls, returns, tail calls and indirect jumps; a compare before a variable shift survives;
  liveness follows every branch; loads and stores are never removed; stack and red-zone code
  is left alone; a `.cfi` directive pins its instruction; relocated instructions are left
  alone; a function with a jump table still validates; context does not cross a label;
  a missing CPU feature blocks `shlx` and `rorx`; a cost model that says no is obeyed; a
  rewrite that reads a register the original did not is rejected; wrong suggestions die in
  the solvers; an assembler that emits anything other than what was proved fails validation;
  an untouched section may not change; no certificate means no rewrite; data in a function
  body declines it.
- **Committed certificates.** All 457 records are re-proved by both solvers, and the 380
  accepted ones are re-checked in AnTT.

Repository gates: `cargo fmt --check` pass, `cargo clippy --locked --all-targets -- -D warnings`
pass, `cargo test --locked` pass, `./target/release/pare-fast --verify-all` verifies all 85
existing certificates. The remaining Python suites: see section 2.6.

## 2.5 Evaluation

Arms: `native` (plain cargo), `roundtrip` (`PARE_ROUNDTRIP=1`), `x86opt`
(`PARE_X86OPT=1 PARE_STRICT=1 PARE_SIMD=0 PARE_BCE=0`, so the pass is measured by itself), and
a fourth arm I added, `noop` (Pare's IR mode with every pass off). Checksums are identical
across arms in every run.

**Dynamic instructions (callgrind `Ir`, exact).**

| workload | native | noop | roundtrip | x86opt | x86opt vs native | x86opt vs noop |
|---|---:|---:|---:|---:|---:|---:|
| roxmltree/huge_xml * | 74,948,626 | 74,948,626 | 74,948,658 | 74,947,436 | -0.002% | -0.002% |
| roxmltree/attributes_xml * | 81,874,013 | 81,874,013 | 81,874,117 | 81,832,311 | -0.051% | -0.051% |
| yazi/deflate_compress | 86,649,564 | 86,649,564 | 86,649,564 | 84,603,572 | **-2.361%** | -2.361% |
| yazi/deflate_decompress | 6,396,473 | 6,405,495 | 6,405,495 | 6,176,267 | **-3.443%** | -3.579% |
| fdeflate/fdeflate_compress * | 50,614,374 | 50,614,374 | 50,614,374 | 50,650,768 | +0.072% | +0.072% |
| fdeflate/fdeflate_decompress * | 8,885,550 | 8,885,550 | 8,885,550 | 8,768,970 | -1.312% | -1.312% |
| image-webp/webp_lossless * | 35,247,290 | 35,353,008 | 35,353,096 | 35,305,630 | +0.166% | -0.134% |
| image-webp/webp_lossy * | 71,525,148 | 71,544,300 | 71,539,774 | 71,350,478 | -0.244% | -0.271% |
| tiny-skia/aa_fill_1024 | 68,917,923 | 68,917,923 | 68,917,923 | 68,586,893 | -0.480% | -0.480% |
| tiny-skia/aa_stroke_1024 | 100,670,075 | 100,670,075 | 100,670,075 | 99,665,713 | -0.998% | -0.998% |
| pulldown-cmark/render_html | 4,837,852 | 4,837,852 | 4,837,878 | 4,837,584 | -0.005% | -0.006% |
| pulldown-cmark/parse | 3,595,756 | 3,595,756 | 3,595,734 | 3,595,398 | -0.010% | -0.010% |
| all workloads | 594,162,644 | | | 590,321,020 | **-0.647%** | |

`*` measured with `-C target-feature=-gfni,-avxvnni` on every arm, because valgrind 3.22
cannot decode those two extensions. Median of the twelve: -0.15%.

Three things in this table need saying plainly.

- **The no-op arm is not always native.** On three workloads Pare's existing IR mode, with
  no pass enabled, already changes rustc's codegen (+0.14%, +0.30%, +0.03%). In
  `HuffmanTree::build_implicit` the two builds differ in register allocation and spills. That
  predates this pass and I did not chase it. It is why webp lossless reads +0.17% against
  native while the pass itself removed instructions there.
- **One workload got worse by the pass's own doing.** fdeflate compress executes 37,218
  more instructions. The pass removed 1,750 executed instructions from `GreedyParser::compress`,
  and the shift left one aligned loop head needing a filler `nop` that falls through 38,968
  times. The cost gate does not see alignment. This is a real defect of the gate.
- **Nothing else went up.** Between the no-op arm and the optimized arm, in all twelve
  workloads, no function executes more instructions except that one, and the count of
  functions that differ is never more than the count of functions rewritten.

**uiCA (Rocket Lake model) on the hottest rewritten loops, before and after.**

| loop | % of workload Ir | instructions | loop Ir | uiCA RKL c/iter | uiCA TGL c/iter |
|---|---:|---:|---:|---:|---:|
| yazi `find_match` | 38.2 | 51 -> 48 | -5.9% | 10.55 -> 7.86 | 10.73 -> 8.26 |
| yazi `inflate` copy step | 34.0 | 19 -> 17 | -10.5% | 3.43 -> 3.04 | 3.43 -> 3.04 |
| fdeflate `Decompressor::read` inner | 10.4 | 15 -> 14 | -6.7% | 2.34 -> 2.00 | 2.34 -> 2.00 |
| tiny-skia `fill_path_impl` | 19.0 | 305 -> 289 | -4.3% | 15.93 -> 16.0 | 17.92 -> 16.91 |
| fdeflate `Decompressor::read` outer | 61.9 | 419 -> 417 | -1.0% | outer loop | |
| yazi `deflate` (untouched) | 33.7 | 39 -> 39 | 0 | 6.94 -> 6.94 | 7.06 -> 7.06 |
| fdeflate `GreedyParser::compress` (untouched) | 49.7 | 16 -> 16 | 0 | 2.99 -> 2.99 | 2.99 -> 2.99 |

**Wallclock** (`taskset -c 0`, 31 order-balanced rounds, median of paired ratios, above 1 is
faster than the baseline).

| workload | native µs | x86opt µs | vs native (IQR) | vs roundtrip (IQR) | noop vs native |
|---|---:|---:|---:|---:|---:|
| roxmltree/huge_xml | 2,646.1 | 2,648.2 | 0.997 (0.055) | 0.989 (0.054) | 1.003 |
| roxmltree/attributes_xml | 2,282.0 | 2,291.1 | 0.992 (0.032) | 1.001 (0.025) | 0.990 |
| yazi/deflate_compress | 3,603.1 | 3,627.3 | 0.993 (0.047) | 0.999 (0.049) | 0.988 |
| yazi/deflate_decompress | 149.3 | 153.7 | 0.998 (0.122) | 0.979 (0.063) | 0.999 |
| fdeflate/fdeflate_compress | 1,561.2 | 1,542.9 | 1.017 (0.064) | 1.006 (0.048) | 1.004 |
| fdeflate/fdeflate_decompress | 238.5 | 235.0 | 0.995 (0.153) | 1.020 (0.084) | 0.995 |
| image-webp/webp_lossless | 1,170.2 | 1,183.3 | 0.990 (0.049) | 0.997 (0.039) | 0.993 |
| image-webp/webp_lossy | 3,187.6 | 3,168.3 | 1.009 (0.023) | 0.996 (0.022) | 1.016 |
| tiny-skia/aa_fill_1024 | 2,406.6 | 2,382.1 | 1.006 (0.051) | 1.013 (0.026) | 1.001 |
| tiny-skia/aa_stroke_1024 | 3,610.0 | 3,582.2 | 1.011 (0.065) | 1.011 (0.048) | 1.006 |
| pulldown-cmark/render_html | 157.7 | 155.9 | 1.009 (0.052) | 1.000 (0.045) | 1.015 |
| pulldown-cmark/parse | 122.2 | 118.9 | 1.011 (0.042) | 1.004 (0.054) | 1.016 |
| median | | | **1.002** | **1.000** | |

12 of 12 at or above 0.97 against native, 12 of 12 against roundtrip. Every ratio is inside
its own interquartile range, and the no-op arm, which changes nothing, moves as much as the
pass does. **There is no wallclock effect to report.** uiCA predicts 11% and 25% fewer cycles
in yazi's two hot loops, 34% and 38% of their workloads, and the clock does not show it.
Either those loops are not uop-bound on this core (the model is a 5-wide Rocket Lake, the
P-cores are wider), or the gain is under a 5 to 12% noise band. I cannot tell which from WSL2.

**A regression the first evaluation found, and its fix.** The first full run showed
roxmltree/huge_xml at 0.945x and then 0.952x in a second independent run, with the no-op arm
at 0.999x and instruction count unchanged. A rewrite had shrunk `parse_start_tag`, and the
linker then placed the next function, `consume_qname` (the hottest loop, 22% of the
workload, never rewritten) 32 bytes earlier, changing how its loop sits against cache lines.
The pass now pads every rewritten function to its original size with unreachable bytes after
its last instruction, so no other function moves. After the fix the same workload reads
0.997x. The same change makes the post-rewrite object differ from the original in the
rewritten function's own text and nowhere else.

**Compile time** (seconds, whole bench build of the crate).

| crate | native | noop | roundtrip | x86opt cold | x86opt warm | AnTT cold | AnTT warm | solvers | uiCA | analysis |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| roxmltree | 1.03 | 1.25 | 1.47 | 16.4 | 10.7 | 6.8 | 0 | 3.5 | 1.2 | 3.1 |
| yazi | 0.61 | 0.81 | 0.98 | 15.4 | 12.3 | 3.6 | 0 | 6.0 | 1.4 | 3.0 |
| fdeflate | 0.63 | 0.92 | 1.27 | 25.1 | 19.9 | 9.7 | 0 | 6.1 | 2.5 | 4.7 |
| image-webp | 1.61 | 1.90 | 2.46 | 37.1 | 36.9 | 7.8 | 0 | 14.2 | 5.6 | 5.8 |
| tiny-skia | 2.64 | 2.88 | 4.15 | 59.6 | 30.1 | 29.3 | 0 | 10.3 | 4.9 | 9.0 |
| pulldown-cmark | 2.01 | 2.32 | 3.36 | 65.5 | 32.8 | 24.7 | 0 | 22.6 | 3.7 | 8.7 |

The brief asked for compile-time cost that is tiny. The formal checker's cost is: zero when
warm. The pass's is not. Ten to thirty seconds per crate go to my Python: 17,492 solver
questions at about 5 ms, most of them redundancy probes that fail, plus decoding and
liveness. That is engineering, not a limit (cache solver verdicts on disk, prune probes,
move the analysis into Rust), but it is what the pass costs today.

## 2.6 Upstream tests and repository suites

**Upstream suites.** `cargo test --release` in each upstream repo with
`RUSTC_WRAPPER=pare-rustc PARE_ENABLE=1 PARE_MODE=ir PARE_CRATES=<crate> PARE_STRICT=1 PARE_X86OPT=1`
and `RUSTFLAGS=-C target-cpu=native`, target directory outside the repo. Two modes: the pass
alone (`PARE_SIMD=0 PARE_BCE=0`), and composed with Pare's SIMD and BCE passes.

| crate | tests passed | failed | rewrites in the test build (alone / composed) | dirty files |
|---|---:|---:|---:|---:|
| roxmltree | 347 | 0 | 44 / 46 | 0 |
| yazi | 16 | 0 | 98 / 98 | 0 |
| fdeflate | 18 | 0 | 99 / 101 | 0 |
| image-webp | 67 | 0 | 361 / 361 | 0 |
| tiny-skia | 219 | 0 | 126 / 124 | 0 |
| pulldown-cmark | 1,458 | 0 | 0 / 0 | 0 |
| all | 2,125 | 0 | | 0 |

Five crates' suites run on rewritten code, harness included. **pulldown-cmark's suite passes
but does not exercise the pass**: in its test build all three of its units were declined
(two that LLVM's text parser cannot re-read, one that failed the identity gate). Its 75
rewrites are exercised only by the two bench workloads, whose checksums match across arms.

**Repository suites.** Every `tools/test_*.py`, one file at a time, as
`PYTHONPATH=tools python3 -B -m unittest <module>`:

| | files | tests |
|---|---:|---:|
| pass | 47 | 913 |
| fail, identically on the base commit `f5af6ce` | 3 | |
| not runnable this way (argument-taking scripts, or need an example binary built first) | 6 | |

The three failing files are `test_pare_cegis` (1 failure, 4 errors), `test_pare_ir` (3
harvest-count failures) and `test_pare_wave3_rattle` (1 failure). I exported the base commit
and ran them there: the same tests fail in the same way, so this branch did not cause them,
and it does not fix them. The brief's premise that the base passes 100% does not hold in
this environment for those three. `tools/test_pare_x86opt.py` is among the 47. The suites
that exercise code this branch changed all pass: `test_pare_lto_roundtrip` (12),
`test_pare_driver_bce` (15), `test_pare_llvm_rewrite` (18), `test_pare_isa` (12),
`test_pare_s1_soundness` (16), `test_pare_loop_tv` (343).

## 2.7 What went wrong along the way, and what it showed

1. **My liveness was unsound for one family, and a trap I was writing caught it.** iced-x86
   reports `shl %cl,%rax` as writing the flags. With a zero count it preserves them, so
   treating "written" as "overwritten" would have let a live compare before a variable shift
   be deleted, and neither the solvers nor AnTT would have objected, because the liveness
   told them the flags were dead. Kill sets for every modelled instruction now come from the
   semantics (a location is killed only if its new value cannot depend on its old one), with
   a conservative family rule for the rest and `bsf`/`bsr` treated as keeping their
   destination. Liveness is in the trusted base. This is the clearest reminder of why.
2. **Layout is a side effect of any size change.** See the roxmltree regression above.
3. **Pare's IR mode is not codegen-neutral on its own.** See the no-op arm above.
4. **A unit LLVM cannot re-read.** The IR for pulldown-cmark's test harness carries a
   `uselistorder` directive on an inline-asm value that LLVM's text parser rejects. The pass
   now declines a unit it cannot print and assemble back, instead of failing a strict build.
5. **Editing the driver from Windows dropped its executable bit**, which broke every
   test-harness link until restored. It is restored in the commit.

## 2.8 Limits, and what would raise them

- **No memory in certificates.** A window may contain loads for the solvers, never for
  AnTT, and stores not at all. The largest waste in the profile (spills and reloads in
  `_normalize_attribute`, 66% of its workload) is out of reach until certificates carry the
  model's memory requests in a user-mode configuration. This is the next thing to build.
- **No bitwise decision procedure in AnTT certificates.** 163 redundancy rewrites (a `test`
  after an ALU operation, an extension of an already extended value, a mask that is already
  applied) were proved by both solvers and refused. They carry about 0.03% of dynamic
  instructions, so the loss is in coverage, not speed. Closing it needs a reflective
  bit-blaster in AnTT.
- **The cost gate is blind to alignment** (fdeflate, +0.07%), and uiCA has no model of the
  cores this code runs on. `lea` folding in particular is priced on Rocket Lake while the
  E-cores are where LLVM's caution comes from. I would not ship the `fuse` move as a default
  on hybrid CPUs without measuring on bare metal with pinned core types.
- **Local only.** Redundancy across join points, loop-invariant constants and
  path-specific facts need dominator-scoped analysis and a free-register argument.
- **Compile time**, as above.
- **Not done from the brief:** no SIMD or loop-kernel synthesis at this layer (the profile
  did not justify it over the existing IR-level kernels), no egglog (the search is four
  moves, an e-graph has nothing to saturate yet), no `adc`/`sbb` or `mulx` chains (they need
  memory), no Sail backend.

---

# 3. Where the environment differed from the brief, and what I touched

- **valgrind was not installed.** I installed 3.22 with `sudo apt-get install valgrind`,
  which pulled in `gdb` and `libc6-dbg`. It cannot decode GFNI or AVX-VNNI, so roxmltree,
  fdeflate and image-webp were measured for `Ir` with those two features disabled on every
  arm. Wallclock always used the unmodified native flags.
- **uiCA has no Raptor Lake, Alder Lake or Golden Cove model.** Its newest are Rocket Lake
  and Tiger Lake. Every cycle prediction here is RKL, with TGL as a cross-check.
- **There is no `llvm-mc`, `opt` or `llvm-objdump`** for this toolchain, only the `llc`
  under `pare-tools`. Assembly goes back through that `llc` as module-level assembly.
- **There is no `train50_harvest` directory.** Train-50 is `train25_harvest` plus
  `train50_extra`, with upstream repos under `train_targets` and `train50_extra`.
- **The x86 model had never been checked on this machine.** Following its README, running
  `env.sh` created the gitignored link `x86-model/antt.lib`, and AnTT's shared cache in
  `~/.cache/antt` now holds the model. The Lean runner `x86-run` is not built and was not
  used.
- **Split hygiene.** I did not read, list, build or run anything under `val16_harvest`,
  `sealed_test` or `sealed_test_v2`. Two things to disclose: an unscoped `find` for a
  valgrind binary early on printed one path under `val_targets` (a file name, nothing read),
  and I read the Iter-9 bench driver in the scratch folder for its Train-50 workload
  definitions, which also lists two Validation bench specs. I used neither.
- **Nothing under `/home/micah/work/pare-ood/pare` was touched.** Scratch, build and bench
  directories are under this worktree's ignored `target/`. All six upstream repos report 0
  dirty files after every run.
- The Part-1 measurement and the first version of the bench harness were done by a
  sub-agent working from my brief. I reran the native and optimized arms myself and the
  counts agree.

# 4. Reproducing

```
cargo build --release --locked
python3 tools/test_pare_x86opt.py                       # 46 tests
python3 benchmarks/x86opt_bench.py build --arms native,noop,roundtrip,x86opt
python3 benchmarks/x86opt_bench.py ir    --arms native,noop,roundtrip,x86opt --out ir.json
python3 benchmarks/x86opt_bench.py wall  --arms native,noop,roundtrip,x86opt --rounds 31 --out wall.json
python3 benchmarks/x86opt_bench.py status               # upstream repos must be clean
python3 tools/pare_x86opt_cli.py unit.ll -o unit.o --report report.json
```

`ANTT_HOME` and `PARE_X86_MODEL` default to `~/rattle-lab/rattle/antt` and
`~/rattle-lab/rattle/x86-model`. `PARE_UICA` defaults to `../ext_tools/uiCA/uiCA.py`.

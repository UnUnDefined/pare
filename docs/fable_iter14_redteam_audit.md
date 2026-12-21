# Iter 14 Wave-2 Track B: prover integration and red-team audit

Branch `feat/iter14-fable-prover-audit`, from `feat/ood-unified` at `1160390`. Everything
below was run on this machine (i9-14900K, WSL2 `ml-workstation`, rustc 1.99.0-nightly /
LLVM 23.1, x86-model `3237c14`) on 2026-12-21, on Train-50 data only. Part 1 is the audit
and integration of `pare_x86_model_engine/bitwise_prover.py` into `pare-x86opt`. Part 2 is
the audit of the five formal-x86 components. Section 2.6 is the defect table.

A finding is called CONFIRMED only where I ran the reproducer myself and saw the wrong
result. Three of the five component audits were done by independent reviewers working in
parallel with their own scratch directories; I re-ran every reproducer they reported, and
the status column says what my re-run showed.

## Bottom line

1. **The bitwise prover's theorems meet the Iter-13 soundness bar. Its headline number does
   not hold on the merged tree.** The two statement shapes quantify over every `CpuModel`,
   every register state, every resolution of choices and undefined results, use the model's
   own `decodeBytes`, compare `rest`, and are checked with no axiom and no hole. No
   hypothesis is weakened. But "77/77 (100%)" was measured against the Iter-12 certificate
   store. On the store that is actually on `feat/ood-unified` it certifies **65 of 72**
   (90.3%), and **6 of the 42 tests in `tools/test_pare_x86_model_engine.py` fail** on the
   merged tree for that reason.
2. **Integrated: proved-but-refused rewrites fall from 125 to 10, distinct refused kernels
   from 72 to 5.** `tools/pare_x86opt/trees.py` writes the statements itself, takes only
   proofs and lemma libraries from the generator, and has every certificate confirmed by
   the independent kernel `antt-core`. I added one proof of my own that the generator
   lacked: a register copy forwarded into any instruction that touches memory, with no
   per-instruction lemma. 550 rewrites are applied in the six bench builds where Iter 13
   applied 465.
3. **The five refusals that remain are all rewrites that drop a load**, which no
   bisimulation can state. Four need a closed form in my Iter-13 memory library for an
   arithmetic instruction with a memory operand, which I did not write. One is a repeated
   load through a non-stack pointer whose alignment premise the engine cannot discharge and
   should not.
4. **I found two holes in my own Iter-12/13 acceptance logic and closed them.** `antt check`
   keeps the word "admitted" for a declaration that rests on an unaccepted axiom, and for a
   file it stopped reading before the end. The old code could have taken either as a
   checked theorem. Neither ever happened (the generated modules contain no axiom and no
   syntax error), but the acceptance rule did not exclude them. It does now, with a test.
5. **`pare_x86_math_synth` has six reproduced wrong-code defects in its IR rewriter**,
   four of them on plain rustc output: dot-product loops with a stride or an element size
   the matcher never checks, a CRC table that is mutable at run time, and a dropped overlap
   guard. Its proof gate passes a CRC kernel with a wrong fold constant, because no proved
   length ever enters the main fold loop, and passes a kernel with a non-linear `imul` in
   it. The shipped kernels themselves are correct in every native test (92,944 CRC checks,
   0 failures).
6. **`pare_x86_cegis_vec` has no wrong-code defect on its live path that we could find**
   (13 rustc-emitted sites, 4,300 guard-page offsets, 26 shapes correctly refused), and
   four holes in its machine-code proof gate. A leaf that never zeroes its accumulator, one
   that indexes its table with a scaled register, one that loads a word where a byte is in
   bounds, and one that uses an aligned load each receive the full certificate and are
   wrong on the processor. No shipped leaf is affected: with those holes closed 29 of 29
   re-proved in the reviewer's run and 28 of 29 in mine, where the 29th killed the solver
   (the intermittent Bitwuzla crash, which fails closed).
7. **`pare_x86_loopsynth` and `pare_inline_vec.py` have no wrong-code defect on their live
   paths that we could find**, and four proof gates that accept a false claim off the live
   path. One LoopSynth acceptance adds a memory read the original loop never makes.
8. **The `∀ n` loop theorem is a real zero-axiom theorem and it does not apply to any
   execution on Linux as stated.** Its hypotheses fix RIP to the absolute addresses `0xCC`
   and `0x30`, require `CR0.AM = 0` (Linux sets it), and assume a memory in which no access
   ever faults. It covers the two loop bodies only: 159 of the kernel's 250 bytes.
9. **None of the three synthesizers' "AnTT certificates" states anything about a kernel.**
   They prove encode/decode round trips and flag facts for a handful of register-form
   instructions. No memory-operand instruction, no loop, no result.
10. **Gates: all pass.** 105 of 105 tests, 2,125 of 2,125 upstream tests alone and composed
    with 0 dirty repositories, `cargo fmt`, `clippy -D warnings`, `cargo test`, and
    `pare-fast --verify-all`. No workload executes more instructions than its no-op build.
    Over 591M instructions the pass removes 0.701% (Iter 13: 0.681%); the newly certified
    rewrites are 0.025 of those 0.701 points. A warm build takes 23.3 s (Iter 13: 25.6 s). A cold
    build is slower than it was: section 1.7.

---

# Part 1. The bitwise and memory prover

## 1.1 What `bitwise_prover.py` states, read line by line

The module generates two shapes of theorem. I read `PRELUDE_SRC` (lines 146-220),
`MEM_LIB_SRC` (222-834), the library generator (837-1170) and both theorem generators
(1424-1527, 1592-1936), dumped one generated module per strategy family, and compared each
`cert` with what `tools/pare_x86opt/antt.py` and `memory/kernel.py` state.

**Register windows** (`generate_pure_theorem`). The statement, for a window of two
compares against one:

```
pub cert : (chP chQ : Nat → Nat → Bool) (aP aQ : Nat → Nat → Nat → Nat) (c : CpuModel) (r : Regs)
    → (t u : Regs)
      × ((Prog.bind (step (chP 0) (aP 0) p0.0 3 c r) λ s1. step (chP 1) (aP 1) p1.0 3 c s1) ≡ ret t)
      × ((step (chQ 0) (aQ 0) q0.0 3 c r) ≡ ret u)
      × (t.rip ≡ r.rip + 3 # 64 + 3 # 64) × (u.rip ≡ r.rip + 3 # 64)
      × (Table.get t.gpr g ≡ Table.get u.gpr g)      -- every live general register
      × (t.flags.f ≡ u.flags.f)                      -- every live status flag
      × (Table.get t.gpr r16 ≡ Table.get u.gpr r16) ... r31
      × (rest t ≡ rest u)
```

**Windows that read memory** (`generate_mem_bisim_theorem`):

```
pub cert : (c : CpuModel) (r : Regs) → ProgEq LiveEq (P as nested binds of rawStep) (Q likewise)
```

where `ProgEq R` relates two effect trees that are both `ret` with `R`-related results, or
both the same `exit`, or both an `ask` of the same request whose continuations are related
for every answer, and `LiveEq t u` is the RIP offset, every live register and flag, R16 to
R31 and `rest`.

| what the Iter-13 bar demands | register windows | memory windows (`ProgEq`) |
|---|---|---|
| every `CpuModel` | yes, `(c : CpuModel)` | yes |
| every register state | yes, `(r : Regs)` | yes, and with no mode restricted (Iter 13 fixes 13 fields with `user`) |
| every resolution of processor choices | yes: `chP chQ : Nat → Nat → Bool`, one per side. Iter 12 binds a fixed-length list of Booleans; a function is no weaker | yes: a choice stays in the tree as a request and the relation must hold for both answers |
| every undefined result, the two sides apart | yes: `aP aQ`, one oracle per side | **the same answer goes to both sides.** See below |
| every memory, every fault pattern | not applicable: `≡ ret t` says no request was made | yes, and stronger than Iter 13: nothing is assumed about how any request is answered. No flat translation, no alignment premise |
| exact `decodeBytes` | yes, `(i : Instr) × (decodeBytes D bytes ≡ some i)` per instruction | yes |
| RIP exactly past each side | yes, both stated | relative only: `t.rip ≡ u.rip + d`. A window is never a branch (the decode shows it), so this is the same claim |
| `rest`, R16 to R31 | yes | yes, inside `LiveEq` |
| `axioms: none`, no hole | yes, by `antt-core` | yes |

**Verdict: no hypothesis is weakened.** Three differences are worth knowing.

1. **Undefined results in a memory window are shared, not independent.** `ProgEq.askEq`
   feeds one answer to both continuations. For Iter 12's statement a live flag may not
   depend on an undefined value at all. Under `ProgEq` it may, if both sides ask for it at
   the same place in the tree. That is the textbook simulation and it is sound as
   refinement: every behaviour of `Q` under the model's nondeterminism is a behaviour of
   `P`. It is a different claim from independence, and the report of either should say
   which it is. The register statement keeps independence, and a test pins it
   (`test_an_undefined_flag_is_not_the_other_sides_undefined_flag`).
2. **The state at a fault is not compared**, in either this statement or Iter 13's. Both
   sides stop with the same `exit`; the registers a signal handler would see are not part
   of it.
3. **`Feature.cmov` is always in the decoder's dialect.** The model's baseline has no CMOV
   and every x86-64 processor does. The dialect only decides which bytes decode.

**A bisimulation cannot say anything about a rewrite that drops or adds an access.** The
two trees must make the same requests. Store-to-load forwarding and repeated loads stay
with `memory/` and its premises. The two are complements, not rivals.

## 1.2 What is wrong around the theorems

None of these is a soundness defect in a theorem. They are defects in the claims, the tests
and the harness.

| # | finding | evidence |
|---|---|---|
| P1 | **"77/77 (100%)" is 65/72 (90.3%) on the merged store.** The store on `feat/ood-unified` is Iter 13's (72 refusals), not Iter 12's (77). 5 load-dropping kernels have no template, and the two `movq (%rax),%r12` forwarding kernels fail in `step1` because the template is written for `movzbl` only (`IsMovzblBasePair ... reads Void`). | `replay_x86opt_refused(certs/x86opt_certs.json)`: `now_certified: 65, still_refused: 7`, 21.3 s |
| P2 | **6 of 42 tests fail on the merged tree**: `test_03`, `test_04`, `test_05` (`72 != 77`), `test_07` (`13 not >= 20`), `test_09`, `test_11` (a hard-coded key that is no longer in the store). The suite passed only against a store that the merge replaced. | `tools/test_pare_x86_model_engine.py`: `Ran 42 tests in 220.6s, FAILED (failures=6)` |
| P3 | **The lemma library is fitted to the refused set.** `shl8_add257_and1_nz`, `sub8_cf_2_lt`, `sub8_cmovae_2_zf_*`, `adc_neg1_cf_bool`, `sbb_self_cf_bool` are each the arithmetic core of one Train kernel. The memory templates know five instruction forms (`movzbl`/`movzwl` from memory, `cmp`, `movq` from memory, `xorb` from memory, `addb $imm`) and four invariants. They are sound. A closure rate measured on the kernels they were written for says little about kernels they were not. | `bitwise_prover.py:1062-1169`, `:517-688`, `:1530-1575` |
| P4 | **The trap test passes vacuously if the library does not check.** `verify_adversarial_traps` counts "not certified". A broken `BitwiseLib` certifies nothing, so 12 of 12 traps would be "rejected". The positive tests in the same suite cover it only by convention. | `bitwise_prover.py:2306-2315` |
| P5 | **A module with an axiom reads as admitted in the first pass.** `antt check` prints `1 declaration(s) admitted, 0 rejected, 0 with holes, 1 axiom` and keeps every count. The generator's per-module rule (`adm > 0 and rej == 0 and holes == 0`) takes that. It is caught later, because the final pass requires exit status 0 and `antt-core`. With `verify_core=False` it is not caught at all. | `bitwise_prover.py:2019-2022`, `antt_runner.py:194-199` |
| P6 | **`run_antt_project` reads megabytes through a pipe and can stall.** `--show NAME --hashes` prints one line for each of about 14,600 items a certificate rests on. With ten symbols the run sat for 11 minutes with the writer blocked in `anon_pipe_write` and the reader in `poll`. A relative `cache_dir` also fails (the child runs in another directory) and is reported as "axioms: failed" for every certificate. Both fail closed. | observed once, on a batch of ten; `antt_runner.py:145-153`, `:222-231` |
| P7 | **Statement and proof come from one function.** Nothing outside the generator says what a module ought to claim, so a bug in the generator's statement would be certified as written. Not a defect found, a property of the design. `trees.vet` is my answer to it. | `bitwise_prover.py:1491-1526` |

## 1.3 What was integrated, and how

`tools/pare_x86opt/trees.py` (new, 627 lines). The division of labour:

- **The statement is written here.** `steps_statement` and `bisim_statement` produce the
  decode claims, `LiveEq` and `cert` from the bytes, the live set and the feature list, and
  nothing else. The assembly text that the generator's proof scripts read is a hint and is
  no part of any statement.
- **The proof is the generator's, and it is not trusted.** A module from
  `generate_pure_theorem` or `generate_mem_bisim_theorem` is taken only if `vet` passes:
  its `use` lines are exactly the vetted ones; every line at column 0 is a comment, an
  `unfolding`, a declaration or an equation of a declared name; no name is declared twice
  or over an imported one; and each of the statement's declarations is, character for
  character, the text this pass wrote. A dropped live flag, another byte, an added premise,
  a redefined `rest`, a second `cert` or an `axiom` line are each refused before the
  checker runs (`test_a_proof_must_state_what_this_pass_states`, nine doctored modules).
- **The vocabulary is pinned.** `resolve`, `step`, `rawStep`, `rest` and the declaration of
  `ProgEq` are what a statement means. Their text is held by SHA-256. If the generator's
  copy changes, every certificate is refused until someone has read the change
  (`test_a_changed_definition_under_the_statements_certifies_nothing` changes `resolve` to
  answer every choice "no" and expects exactly that).
- **Two checkers.** `antt check`, then `antt-core --allow-native-ext nat` on a fresh folder
  holding only the model's checked files and this run's. By its documentation the second
  re-checks every item with the proved kernel, takes nothing from a cache on trust, and
  refuses a folder with one item that has no proof. It is asked by name for one definition
  (`Roll.all`) whose body names every `cert` of the run, and must print `axioms: none` for
  what that rests on and end with `passed`. One query, about 3 MB of output, whatever the
  size of the batch, written to a file and not a pipe.
- **One proof is mine: `forward_module`.** `copy ; I` against `copy ; I'` where `I'` reads
  the copy's source where `I` read its destination. Lemma `regs_same`: a register file in
  which one register is overwritten by the value another holds, where the two were equal,
  is that register file. Then `I` and `I'` are run from the state in which both registers
  are one term, where the model's two trees are the same tree, and `ProgEq_refl` closes it.
  No lemma about `I` is needed. It certifies loads, stores, arithmetic on memory and indexed
  addresses, where the generator's template covered `movzbl` alone.

Wiring: `X86_64.certify_many` asks the four Iter-13 strategies first. What they leave, and
the two families they were never asked (a load in the window, a conditional move), goes to
`trees.certify`. `PARE_X86OPT_TREES=0` switches that off. `antt.prover_id` includes the
generator's source and libraries, so a refusal is re-asked when any of them changes.

**What a `trees` certificate rests on**, beyond Iter 12 section 1.4:

1. The statement: this file's generators, the four pinned definitions, `ProgEq`.
2. The elaborator of `antt check`, which decides what term a text means. No second program
   checks that. The proved kernel then checks the term.
3. The native-arithmetic extension `nat` (bignum arithmetic answered by native code: 5,900
   of the 14,600 items under a typical certificate took an answer from it).
4. For a memory window: nothing about memory. For the state at a fault: nothing (1.1).

## 1.4 Two holes in my own acceptance logic

Found while testing how an axiom is reported. Both are in `antt.check_all` and
`antt.check_memory` as written in Iter 12 and 13.

| # | hole | what could have gone wrong | fix |
|---|---|---|---|
| S1 | The verdict line was matched by prefix. `N declaration(s) admitted, 0 rejected, 0 with holes; stopped before the end of the file` counted as whole. | A module whose text broke after its decode declarations would have been "accepted" with its `cert` never read. The decode declarations come first and `cert` last. | `antt.verdicts`: a line may carry the three counts and one of two exact notes about the cache. Anything else is a rejection. |
| S2 | "No axiom" was the absence of the word on the module's own lines. For a module that rests on an axiom declared elsewhere, `antt check` says so only in a closing line that begins `antt-project.json:`, and exits 1. Neither was read. | A certificate resting on an axiom of a dependency. The model and the two libraries declare none (`grep` finds 0), so nothing could rest on one. | A run that prints `AxiomNotAccepted` has no verdict at all. |

Also fixed: a cached module with a rejected declaration prints `admitted, 1 rejected
(unchanged ...`, which the old pattern did not match, so it was asked again alone, to no
effect but time.

Honest severity: neither hole was reachable with the modules this pass generates, and all
488 certificates in the store were re-checked after the fix. They were holes in the rule,
and the rule is what a certificate is.

**Not done:** the four Iter-13 strategies are still confirmed by `antt check` alone. The
proved kernel is asked only for `trees` certificates. AnTT's own overview says "for a
verdict that matters, recheck with the proved kernel". Running `antt-core` over the whole
committed store in `test_committed_certificates_hold` would close this at no build-time
cost. It needs the old path moved to an isolated cache folder first.

## 1.5 Result

Six bench crates, cold (no certificate, nothing kept). The middle column is today's tree
with `PARE_X86OPT_TREES=0`: what Iter 13's strategies do on the merged base.

| | Iter 13 (its report) | today, new strategies off | today, new strategies on |
|---|---:|---:|---:|
| proved by Bitwuzla + Z3 | 697 | 696 | 656 |
| certified by AnTT | 487 | 489 | 574 |
| **proved, not certifiable, not applied** | **125** | **123** | **10** |
| certified and applied | 465 | 469 | 550 |
| applied `redundant` | 34 | | 109 |
| applied `forward` | 2 | | 6 |
| applied `fuse` / `dead` / `reload` | 303 / 103 / 23 | | 308 / 103 / 24 |
| distinct certificates accepted | 416 | 421 | 488 |
| **distinct kernels refused** | **72** | **71** | **5** |

Three cold builds with the new strategies on gave the same 493 verdicts.

New certificates by strategy: 288 `omega`, 95 `refl`, 12 `bits`, 26 `memory` (the four
Iter-13 strategies and the memory library, 421), and 67 from `trees`: 36 `steps-simp_grind`,
25 `bisim-tail`, 3 `bisim-forward`, 1 each of `steps-refl`, `steps-reflect_bits`,
`steps-grind_all`.

"Proved by both solvers" is lower than in Iter 13 because a refused rewrite was proposed
again in the engine's second pass over a function, and counted again. Fewer are refused.

The five refusals:

| kernel | why |
|---|---|
| `movq %rbx,0x70(%rsp) ; cmpq 0x70(%rsp),%r8` → `... ; cmpq %rbx,%r8` | no closed form for `cmp` with a memory operand in `memory/lemmas.py` |
| `movq %rsi,8(%rsp) ; cmpq $0x20,8(%rsp)` → `... ; cmpq $0x20,%rsi` | same |
| `movq %r9,8(%rsp) ; cmpq 8(%rsp),%rbx` → `... ; cmpq %r9,%rbx` | same |
| `movq %r12,0x10(%rsp) ; addq 0x10(%rsp),%r8` → `... ; addq %r12,%r8` | same, for `add` |
| `movq (%rbx),%rdi ; movq (%rbx),%rdi` → `movq (%rbx),%rdi` | the slot is not a stack slot, so its alignment is not known. Correctly refused |

Each drops a load, so the two effect trees differ and no bisimulation exists. The first four
need `exec_cmp_load64`-style lemmas in the Iter-13 library and a new instruction shape in
`memory/kernel.py`. I did not write them: 10 sites, and the Iter-13 census puts the dynamic
weight of this whole class at 0.008%.

## 1.6 Adversarial tests

`tools/test_pare_x86opt.py`: **105 tests, all pass** (92 in Iter 13), 252 s including the
recheck of all 488 committed certificates, 67 of them through both checkers. New class
`EffectTreeProofs` (12 tests) and one new test in `FormalModel`; two Iter-13 tests changed
meaning and say so.

| test | what must hold |
|---|---|
| `test_steps_decide_what_evaluation_and_arithmetic_left` | four kernels refused in Iter 13 are certified, each first proved by both solvers: a compare with operands swapped (ZF), a dead compare beside a `cmov`, `movl %ebx,%ebx` after `cmovbl` (it already cleared the upper half), an exclusive-or undone |
| `test_steps_refuse_what_is_wrong` | 11 wrong rewrites: the swapped compare with CF or SF live; `cmov` as `mov`, as the opposite condition, removed; the 64-bit `cmov` that does not clear the upper half; `test` after a shift by `%cl` (a count of zero keeps the flags); after a shift by one with CF live; another bit tested; another register; `bswapl` twice removed (it clears the upper half, which I got wrong myself and the solvers caught) |
| `test_an_undefined_flag_is_not_the_other_sides_undefined_flag` | with AF live, a second `test` may not be dropped: the two sides resolve AF apart |
| `test_bisimulation_drops_what_context_with_a_load_makes_redundant` | three kernels with a load in the window certified as `bisim-tail` |
| `test_bisimulation_refuses_what_is_wrong` | 7 wrong rewrites: a 32-bit addition between the byte load and its extension; a load that overwrites either side of a copy; a dropped repeated load; a dropped dead load; a dropped repeated store; a store of another register |
| `test_a_copy_is_forwarded_into_any_instruction_that_touches_memory` | load, store, `add` from memory, indexed `cmpb`, a load that overwrites its own base |
| `test_forwarding_refuses_what_is_wrong` | a 32-bit copy is not the pointer; another displacement, register, width, stored register, stored byte register |
| `test_statements_quantify_over_everything_and_assume_nothing` | the text of both statements: binders, both RIP claims, `rest`, R31, exact bytes; the bisimulation has no premise |
| `test_a_proof_must_state_what_this_pass_states` | nine doctored register modules and two doctored bisimulations are refused by `vet`; a wrong hint fails in the checker |
| `test_a_changed_definition_under_the_statements_certifies_nothing` | the pin |
| `test_an_axiom_is_no_proof_and_the_second_checker_confirms_the_rest` | a `cert` over an axiom is not confirmed; a sound module in the same run is, with `axioms: none` and `passed` in the kernel's log |
| `test_end_to_end_with_a_load_in_the_window` | the engine applies a `bisim-tail` rewrite with certificates required, and leaves the wrong variant alone |
| `test_a_verdict_line_that_says_more_than_the_counts_is_no_acceptance` | S1 and S2 |

Before the tests, 38 rewrites (20 true, 18 false) were put to the new path in one batch:
**0 false accepts**; 6 true ones not certified (`test` after `and` on a byte register, `not`
twice, `neg` twice, `rol` then `ror`, `imul $3` against `lea`, a store between a copy and its
repeat).

## 1.7 Measurements

### Dynamic instructions

callgrind `Ir` on the timed region, two iterations after warm-up, every arm rebuilt from the
same sources, as in Iter 13. `*`: measured with `-C target-feature=-gfni,-avxvnni` on every
arm (valgrind 3.22 cannot decode either). The last two columns are the same build with
`PARE_X86OPT_TREES=0`, a second cold build with its own cache, and the difference.

| workload | native | noop | roundtrip | x86opt | vs native | vs noop | Iter 13 vs its noop | new strategies off | their effect |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| roxmltree/huge_xml * | 74,948,660 | 74,948,488 | 74,948,660 | 74,947,300 | -0.002% | -0.002% | -0.002% | 74,947,300 | 0 |
| roxmltree/attributes_xml * | 81,738,158 | 81,806,867 | 81,738,158 | 81,629,206 | -0.133% | -0.217% | -0.051% | 81,629,206 | 0 |
| yazi/deflate_compress | 86,649,468 | 86,647,538 | 86,649,468 | 84,601,386 | -2.364% | -2.361% | -2.361% | 84,601,354 | +32 |
| yazi/deflate_decompress | 6,396,473 | 6,405,495 | 6,405,495 | 6,155,915 | -3.761% | -3.896% | -3.896% | 6,155,915 | 0 |
| fdeflate/fdeflate_compress * | 50,614,310 | 49,291,276 | 50,614,342 | 49,288,112 | -2.620% | -0.006% | -0.005% | 49,288,762 | -650 |
| fdeflate/fdeflate_decompress * | 8,885,550 | 8,890,256 | 8,885,550 | 8,773,684 | -1.259% | -1.311% | -1.312% | 8,773,684 | 0 |
| image-webp/webp_lossless * | 35,252,028 | 35,376,384 | 35,357,746 | 35,333,432 | +0.231% | -0.121% | -0.135% | 35,333,430 | +2 |
| image-webp/webp_lossy * | 71,528,231 | 71,566,906 | 71,542,329 | 71,375,386 | -0.214% | -0.268% | -0.278% | 71,375,361 | +25 |
| tiny-skia/aa_fill_1024 | 68,918,043 | 68,271,559 | 68,917,955 | 67,949,143 | -1.406% | -0.472% | -0.480% | 68,011,507 | -62,364 |
| tiny-skia/aa_stroke_1024 | 100,670,147 | 99,706,975 | 100,670,107 | 98,722,045 | -1.935% | -0.988% | -0.998% | 98,804,895 | -82,850 |
| pulldown-cmark/render_html | 4,837,916 | 4,839,528 | 4,837,916 | 4,835,882 | -0.042% | -0.075% | -0.077% | 4,835,884 | -2 |
| pulldown-cmark/parse_all_options | 3,595,820 | 3,597,432 | 3,595,820 | 3,593,696 | -0.059% | -0.104% | -0.106% | 3,593,698 | -2 |
| all workloads | 594,034,804 | 591,348,704 | 594,163,546 | 587,205,187 | -1.150% | -0.701% | -0.681% | 587,350,996 | -145,809 |

- **No workload executes more instructions than its no-op build: 0 of 12.**
- **Over all workloads: -0.701% against no-op** (Iter 13: -0.681%).
- **The 85 newly applied rewrites remove 145,809 executed instructions, 0.025%**, and
  almost all of it is tiny-skia (-0.09% on both workloads). Certifying a rewrite does not
  make its site hot. That is the honest size of this iteration's effect on speed.
- Differences of a few tens of instructions are below what this harness resolves: `native`
  itself differs by up to 60 between the two runs (it is not rebuilt between them).
- The no-op arm is no longer close to native: Pare's bounds-check pass is on by default in
  IR mode on this branch and removes 2.6% of fdeflate compress and 0.9% of tiny-skia by
  itself. "vs native" therefore mixes two passes; "vs noop" is this pass alone.

### Compile time

Whole `cargo build --release` of the bench binary and its crate, seconds, six crates
summed. "Alone" sets `PARE_BCE=0 PARE_SIMD=0` in both arms, which is the configuration
Iter 13's figures correspond to; the default configuration now also runs Pare's
bounds-check pass, which costs more than this pass does when warm.

| build | Iter 13 | Iter 14 |
|---|---:|---:|
| native | 7.93 | 7.74 |
| IR mode without this pass, alone | | 8.06, 8.08 |
| **warm, alone** | **25.55** | **23.23, 23.36** |
| IR mode without this pass, default | | 34.37, 34.65 |
| warm, default | | 49.23, 49.63 |
| from the shipped store only, default | 66.8 | 88.2 |
| cold, new strategies off, default | 349.3 | 235.6 |
| **cold, new strategies on, default** | | **455.0** |

Warm per crate, alone: roxmltree 2.51, yazi 2.00, fdeflate 2.86, image-webp 4.11, tiny-skia
5.91, pulldown-cmark 5.97. Inside the pass, warm, summed: analysis 4.8, encoding 0.8,
solvers 0.4, uiCA 0.5, certificates 0.2, assembling and validating 2.0, total 13.7 s
(Iter 13: 15.0 s).

- **A warm build is where it was**: 23.3 s against 25.6 s, 2.9x the same build without the
  pass. Certificates are looked up, so the new strategies cost nothing there.
- **A cold build pays for them, nearly double.** 455.0 s against 235.6 s for the same tree
  with `PARE_X86OPT_TREES=0`, measured back to back on a quiet machine. All of it is the
  checkers: 366.0 s of certification against 147.4 s. A codegen unit with anything left
  over pays up to six further `antt check` runs, each of which elaborates the two lemma
  libraries again in a fresh folder, and one run of the proved kernel over about 470
  modules. I did not optimise this. Sharing one folder between the first rounds and
  asking the kernel once per build instead of once per unit would remove most of it.
  (Iter 13's own cold figure, 349 s, was taken on a busier machine: today the same
  strategies take 236 s.)
- Two earlier cold builds are not in the table because they were not clean: 519 s while my
  own test runs were using the checker, and 643 s in which one codegen unit sat 270 s in a
  checker run while a reviewer's crash tests were going through WSL's crash capture. Both
  produced the same 493 verdicts as each other.

### Upstream test suites

`cargo test --release` in each upstream repository under `RUSTC_WRAPPER=pare-rustc
PARE_ENABLE=1 PARE_MODE=ir PARE_CRATES=<crate> PARE_STRICT=1 PARE_X86OPT=1`,
`RUSTFLAGS=-C target-cpu=native`, target directory outside the repository. "Alone" adds
`PARE_SIMD=0 PARE_BCE=0`; "composed" leaves Pare's other passes on.

| crate | tests passed | failed | rewrites in the test build (alone / composed) | Iter 13 | units declined | dirty files |
|---|---:|---:|---:|---:|---:|---:|
| roxmltree | 347 | 0 | 49 / 51 | 46 / 48 | 0 | 0 |
| yazi | 16 | 0 | 105 / 106 | 104 / 105 | 0 | 0 |
| fdeflate | 18 | 0 | 142 / 146 | 108 / 112 | 0 | 0 |
| image-webp | 67 | 0 | 452 / 454 | 413 / 415 | 0 | 0 |
| tiny-skia | 219 | 0 | 173 / 171 | 140 / 138 | 0 | 0 |
| pulldown-cmark | 1,458 | 0 | 0 / 0 | 0 / 0 | 3 of 3 | 0 |
| all | **2,125** | **0** | 921 / 928 | 811 / 818 | | **0** |

- **2,125 of 2,125 pass, alone and composed, with 0 dirty files in all six repositories.**
- The test builds are other codegen units than the bench builds, so they ask for
  certificates the store does not hold: 219 new ones in the alone run, 19 of them from the
  new strategies (8 `bisim-tail`, 5 `bisim-forward`, 6 `steps`).
- **That is the out-of-sample measure of the generator's templates, and it is 19 of 23.**
  Four new kernels with a load in the window were refused: `movzwl mem ; xorw mem,%cx ;
  movzwl %cx,%ecx` and three `movzwl mem ; andw %r,%cx ; movzwl %cx,%ecx`. The library has
  the byte version of that fact (`Ensures_xorb_mem_byte`) and not the 16-bit one. On the
  bench builds, which the library was written against, nothing of this kind is refused
  (P3).
- pulldown-cmark's suite passes and does not exercise the pass, as in Iter 12 and 13: all
  three units of its test build are declined (two that LLVM cannot re-read, one that fails
  the identity gate).

## 1.8 Gates

All run on the final code.

| gate | result |
|---|---|
| `cargo fmt --check` | pass |
| `cargo clippy --locked --all-targets -- -D warnings` | pass |
| `cargo test --locked` | pass, 10 tests |
| `./target/release/pare-fast --verify-all` | "verified ALL 85 dual-AnTT (axioms: none) certs" |
| `tools/test_pare_x86opt.py` | 105 of 105 |
| upstream suites under `PARE_X86OPT=1 PARE_STRICT=1` | 2,125 of 2,125, alone and composed |
| upstream repositories | 0 dirty files in all six |

I did not run the other Python suites to completion: no file outside this pass changed.
`tools/test_pare_x86_model_engine.py` was run once, as part of the audit, and fails 6 of 42
on the merged base (P2). It is not mine to edit.

---

# Part 2. Red-team audit of the five formal-x86 components

`pare_x86_model_engine/isa_miner.py` was not audited: it is none of the five.

## 2.1 `pare_x86_model_engine/loop_theorem.py`

I read `LOOP_PRELUDE_SRC` (lines 91-737) and the generator (918-1467) in full and confirmed
that the two theorems check today (the loop tests are among the 36 that pass in the
engine's suite). The final statement, `loop_correct_all_n` (1370-1385):

```
(n : Nat) (c : CpuModel) (mem0 : Contents) (r0 : Regs) (dst0 src0 : Nat)
  → Flat64 r0
  → r0.rip ≡ (if n == 0 then 0xE5 # 64 else 0xCC # 64)
  → rdi ≡ dst0 # 64 → rsi ≡ src0 # 64 → r9 ≡ n # 64
  → ValidSlice dst0 src0 n → n < 2^64
  → (r_f, mem_f) × (execLoop n c mem0 r0 ≡ ok r_f mem_f) × (r_f.rip ≡ 0xE5 # 64)
      × (limbs of dst after + CF * 2^(64n) ≡ limbs of dst before + limbs of src + CF before)
      × callee-saved registers equal × (rest r_f ≡ rest r0) × memory outside dst unchanged
```

This is a genuine theorem about the model's `decodeBytes` and `Instr.dispatch`, by
induction on `n`, with no axiom. The arithmetic (`adcx64_carry_spec`, `limbsVal`) and the
proof that `dec` keeps CF are real. **What it is a theorem about is narrower than "the
loop":**

| # | gap | where | consequence |
|---|---|---|---|
| L1 | **RIP is an absolute constant.** `r0.rip ≡ 0xCC # 64` (tail), `0x30 # 64` (unrolled loop): the offsets inside the assembled kernel. | `:1236`, `:1372`, specs `:764`, `:840` | The theorem covers a kernel loaded at address 0. No process maps code there. A test instantiates another address (`0x402000`) by regenerating the module; no theorem quantifies over the load address. The jump is relative, so the generalisation is surely true, and it is not proved. |
| L2 | **`Flat64` requires `CR0.AM = 0`.** | `:185-191`, used by `checkAlignment_flat64 :487-491` | Linux runs with `CR0.AM = 1` (alignment checking is then decided by `EFLAGS.AC` at ring 3). The hypothesis is false in every Linux process. The accesses are 8-aligned by `ValidQwordAddr`, so the check could have been discharged from alignment with `AM` either way, as Iter 13's `user` does. |
| L3 | **`runFlat` is one machine, not every machine.** `Req.translate` always answers `ok` with the identity; `Req.choice` is answered `false`; `Req.any` is answered `0`; `Req.fence` is ignored; any other request is a fault. | `:151-160` | No page fault is ever considered: the theorem holds in a world where every address is mapped and writable. One resolution of every processor choice and every undefined value. The loop's instructions leave no flag undefined and ask no choice on aligned qwords, so this costs nothing here, but the statement does not say so and the same prelude would silently cover one resolution for an instruction that does. |
| L4 | **Instructions are not fetched.** `execLoop n` applies the decoded body `n` times; RIP is a number that is tracked and compared. | `:1023-1035` | That the bytes at RIP are the body, and stay so, is assumed. `ValidSlice` lets `dst` overlap the addresses RIP ranges over. On a real machine code pages are not writable, which is L3 again. |
| L5 | **Disjoint, aligned, low-half slices.** `dst % 8 = 0`, `src % 8 = 0`, both ends below 2^47, and `dst + 8sn ≤ src` or `src + 8sn ≤ dst`. | `:1039` | `dst == src` (doubling in place) and any overlap are outside the theorem, although the body is correct for `dst == src`. Unaligned limbs are outside. No wraparound is possible under the bound, which is right. |
| L6 | **`n = 0` is covered by assuming the loop is not entered.** For `n = 0` the hypothesis is `rip ≡ exit`. | `:1372`, `:1387` | The body is `do ... while (--n)`. Entered with a count of zero it runs 2^64 times. That it is not is the wrapper's job, and the wrapper is not in the theorem. |
| L7 | **Two loop bodies, not the kernel.** 25 + 134 = 159 of 250 bytes. | bytes `0x00-0x2F`, `0xB6-0xCB`, `0xE5-0xF9` | Outside: the empty-length exit, the split of `len` into groups and tail, `neg rcx` turning `carry_in` into CF, `mov eax,0 ; adcx rax,rax ; mov rcx,rax` carrying CF from the unrolled loop to the tail through a register, the second `neg rcx`, the carry-out and `ret`. Each is a place a carry can be lost. Nothing composes the two theorems. |
| L8 | **The bytes are tied to the shipped kernel by a comment.** | `:740-771`, `:774-847` | I checked: `synth_adx_add_carry().code_bytes[0xCC:0xE5]` and `[0x30:0xB6]` equal the theorem's bytes today. No test asserts it. If the synthesizer changes, the theorem keeps proving the old bytes. |
| L9 | **It is one proof, not an engine.** The generator asserts `len(body) == 3*stride + 4` and writes `match_*` lemmas for exactly `mov ; adcx ; mov` per limb, two `lea`, `dec`, `jne`. | `:921`, `:978-1014` | The two "mutated loop" traps fail at the structural match, before any semantics. They show the template rejects other code. They do not show that a wrong loop of the right shape would be refused. |

Verified solid: the induction itself; the decode proofs; `adcx64_carry_spec`; that `dec`
preserves CF, proved from `Arithmetic.run`; the memory frame (bytes outside `dst` are
unchanged); the `jne` case split on ZF.

To make it the theorem its docstring describes: quantify over a base address (L1), replace
`cr0.am ≡ false` by the alignment that is already assumed (L2), state it over a `World` of
faults as `memory/Prelude.antt` does (L3), add a test that the bytes are the synthesizer's
(L8), and prove the 91 bytes of glue (L7).

## 2.2 `pare_x86_cegis_vec`

Audited by an independent reviewer; reproducers re-run by me
(`target/fable14/logs/verify-cegis.log`). Paths are relative to
`tools/pare_x86_cegis_vec/`. **No IR input was found that the live path miscompiles.** The
weak part is the machine-code proof gate: four modelling holes, each shown by a one-line
mutant of a leaf the synthesizer itself emitted, which receives the same full certificate
as a shipped leaf (Bitwuzla unsat, Z3 unsat, AnTT `axioms: none`) and is wrong on the
processor. No leaf the synthesizer emits today falls in those holes: the 29 shipped leaves
re-prove with symbolic scratch registers, symbolic YMM state and unaligned bases (29 of 29
in the reviewer's run; 28 of 29 in mine, the other being a solver crash, C5).

| # | sev | live | where | defect | counterexample |
|---|---|---|---|---|---|
| C1 | High, gate | no shipped leaf affected | `smt_verify.py:878-889`, `:953` | Caller-saved registers and all 16 YMM registers start as the constant 0, so a leaf that reads a register it never wrote is proved correct. | the count leaf without `xor eax, eax`: with `RAX = 0x1000` at entry it returns 4099 for 3 quotes. The scan leaf without `vpxor ymm11,ymm11,ymm11` returns 0 where 20 is expected. End to end: a Rust `count` over 100 bytes with 3 quotes returns 99. |
| C2 | High, gate | no shipped leaf affected | `smt_verify.py:990-995`, `:1002-1014` | A table read through a symbolic index is modelled as `table[index & 0xFF]`: scale, displacement and upper index bits are dropped. The comment at `:1011` says "Require idx_bv < 256"; nothing checks it. | `cmp byte ptr [r9+rcx*2],0`: on `A*10 " A*21` it returns 32 and copies the quote, where 10 is expected. End to end: Rust `copy(src, dst, 100)` with a quote at 10 returns 100 and writes `"` to `dst[10]`. |
| C3 | High, gate | no shipped leaf affected | `smt_verify.py:1141`, `:1154`, `:1164`, `:1146-1149` | `MOV`/`MOVZX`/`CMP` memory operands are always one byte wide, for the value and for the bounds check. | `movzx ecx, word ptr [rsi+rax]` is certified in bounds; SIGSEGV when the group ends at a page boundary with the stop byte at index 31. |
| C4 | High, gate | no shipped leaf affected | `smt_verify.py:864-865`, `:1220`; `proof.py:78`, `:83-85` | Only the bases `0x100000` and `0x200000` are ever checked, and `VMOVDQA` is executed as `VMOVDQU`: alignment faults are invisible. | `vmovdqa ymm0,[rdi+rax]` returns 10 on an aligned buffer and dies with SIGSEGV on an unaligned one. |
| C5 | Medium | yes, fails closed | `proof.py:78`, `:83` into `smt_verify.py:416`, `:527` | The stock gate `proof.machine()` dies with SIGSEGV inside the solver on a legal leaf. It aborts the build. | a `scan_and_copy` leaf with a 256-entry table predicate: 1 of 4 fresh interpreters crash by default, 4 of 4 with a 256 MiB stack, all in Bitwuzla; an earlier run crashed once inside Z3. The implementer's report calls the root cause open; this is a reproducer, not a diagnosis. If it is memory corruption in the proving process, the "unsat" verdicts that survive deserve less trust. That last part is plausible only. |
| C6 | Medium | no: census | `ir_lift.py:1031`, `:1058`, `:1087`, `:1208-1243` | The census lifter samples the parameter at 6, 4 or 3 values and the accumulator at 4 seeds below 256, and returns specs that are not the loop. | a saturating counter is lifted as `count_match` (IR loop 300, certified leaf 1000). The live validator rejects both. The census figure in the implementer's report comes from this lifter. |
| C7 | Medium | no: calls are fixed at 32 bytes | `smt_verify.py:1525` | The standalone verifier checks lengths `(0,1,15,31,32,33,64)` and reports "verified". | a count leaf whose vector loop accumulates in `AL`: verified; 1000 quotes gives 232. |
| C8 | Medium | needs write access to `$PARE_CACHE` | `ir_rewrite.py:49-51`; `proof.py:110-114`, `:135-138` | The proof store is accepted on an unkeyed hash. | a planted 199-byte file makes `x == 5` come back unsat/unsat; a planted `<symbol>.json` makes a leaf that `certify` rejected come back `cache_hit=True`. Disclosed in the implementer's report. |

Why C1 to C4 fool both solvers: Bitwuzla and Z3 are given formulas produced by one
hand-written Python executor and constant folder. Two solvers guard against a solver bug.
They do not guard against the model they are both handed.

**What the AnTT certificate proves** (`antt_cert.py:134-137`, `:139-323`, `:364-427`). For
each distinct register-only AVX2/GFNI/BMI1/POPCNT/VZEROUPPER instruction:
`encode (baseline long64 feats) I ≡ some bytes` by `refl` and `decodeBytes bytes ≡ some I`
by the model's round-trip lemma; one statement per feature class that the encoder returns
`none` without the feature; and, for GFNI leaves, one fixed evaluation of the bit-reverse
matrix on four bytes, whatever matrix the leaf uses. **Nothing about execution, memory,
control flow, the loop, the spec or the scalar loop.** The `"` scan leaf has 30 instructions
and 27 distinct encodings, of which 4 have a statement. Four wrong variants of that leaf get
the identical certificate. Bit-reverse, Gray code and rotate-left-3 maps get the identical
certificate, "semantic" statement included. The answer to the question asked is: encode,
decode and feature gates only.

**Other limits.**
- **The emitted group loop is not verified.** `induction`, `schedule` and `disjoint`
  (`ir_rewrite.py:60-128`) are closed lemmas over fresh variables. With the loop bound
  changed in memory from `n-32` to `n`, all 13 sites still pass every proof, `llc` accepts,
  and the binary segfaults. The implementer's report does say the IR emitter is trusted.
- **Scope of the machine proof:** one length (32) at two concrete address pairs. Address
  independence and the composition of groups are by argument, not mechanized.
- **Over-read:** a scan reads up to 31 bytes past the scalar loop's last read. The only
  justification is that the group stays inside one 4 KiB page (`ir_rewrite.py:378-381`,
  `:423-426`). That is sound for faults. ASan and memcheck will flag it.
- **Certificates are carried, not re-checked.** No code reads `certs/*.json`. On a cache
  hit AnTT is not run and statement hashes are matched only against `[0-9a-f]{64}`.

**Verified solid.**
- 13 rustc-emitted sites (scan, table scan, all, eq/ne needle, pointer result, copy,
  counts, four maps), scalar IR against rewritten IR: identical over 18 lengths × 4
  alignments × 120 patterns with destination canaries, 11 lengths × 23 overlap deltas, and
  4,300 guard-page offsets, including a bound of 2^40 with the stop byte inside the mapping
  and a destination unmapped from the stop index on. 0 faults. Lengths above 2^32 identical.
- 10 hand-written shapes identical in the same modes: pointer induction with a second
  live-out, run-time start and end, three exits with distinct live-outs, a nested inner
  scan, a count feeding a scan bound.
- 26 shapes refused with the right reason: stateful, saturating and by-two counts, a map
  live-out, a load ahead, previous-byte state, stride 2, i32 induction, backward, a mutable
  table, a store before the exit, `freeze`, `sext`/`ashr`, volatile, atomic, a second
  stream, calls, a reloaded bound.
- The gate does catch data-path errors: a constant bit flip, a shifted load, step 33,
  index+1 and an immediate flip all come back sat/sat.
- Any exception keeps the original object (`pare_llvm_driver.py:175-187`, `:623-628`).

## 2.3 `pare_x86_math_synth`

Audited by an independent reviewer; every reproducer below was re-run by me
(`target/fable14/logs/verify-math.log`). "E2E" means the original IR and the rewritten IR
were both compiled with the repo's `llc`, linked, and run on the same inputs. Paths are
relative to `tools/pare_x86_math_synth/`.

**The question asked: is checking coordinate basis vectors plus linearity enough for all
byte arrays, or could a non-linear operation slip past? It can, and one did.** The argument
"linear map, agrees on a basis, therefore equal" needs the map to be linear. The kernel-side
audit establishes linearity for six mnemonics (`ADD`, `SUB`, `NEG`, `AND`, `OR`,
`PCLMULQDQ`) and says nothing about `IMUL`, `MULX`, `ADC`/`SBB`, `ADCX`/`ADOX`, `INC`/`DEC`,
`SETB`, `VPADDD`, `VPMADDWD`, `VPMADDUBSW` or a data-controlled `PSHUFB`. A kernel with
`imul ecx, r8d` computing `32 * (bit0(init) & bit8(init))` returns `verified=True, method
gf2_linearity_and_coordinate_subspace_unsat` from both solvers and passes `attestation`; run
natively with `init = 0xffffffff, n = 16` it returns `0xb2413e98` where CRC-32 is
`0xb2413eb8` (M8). The 8-bit coordinate subspaces cannot see a term that needs two different
bytes to be non-zero, which is exactly what a product of two bits is. The same hole exists
on the IR side (M6).

Second, **the argument is made for fixed lengths, and none of them reaches the fold loop.**
The proved lengths are `(0, 1, 15, 16, 63, 64, 65)` for the 64-byte kernel and up to 129 for
the 128-byte one. `.Lloop64` needs `n ≥ 128` and `.Lloop128` needs `n ≥ 256`. There is no
induction over fold steps: `proof.induction()` is a 64-bit index and bounds lemma. So the
constants that only the main loop uses (`rk512`, `rk1024`) appear in no proved instance.

### Wrong code from the IR rewriter

| # | sev | where | defect | counterexample (my re-run) |
|---|---|---|---|---|
| M1 | Critical | `ir_rewrite.py:2019-2039`, `:2313` | The dot matcher never relates the GEP element size to the load width. | `for (x, y) in a.iter().zip(b) { acc += x[0] as i32 * y[0] as i32 }` over `&[[u8;2]]`, `opt-level=s`: rewritten to the contiguous `avx2_dot_u8_i8_i32`. n=32: original 59177, rewritten 13223. An unaligned `i16` read at every byte offset is rewritten at O1 to O3 and Os: n=32 original -600945582, rewritten 779566838; on a guard page the original returns and the rewritten binary dies with SIGSEGV (it reads 2n bytes where the loop reads n+1). |
| M2 | Critical | `ir_rewrite.py:2026-2031`, `:2114` | The dot index variable is never tied to the trip counter. | `for _ in 0..n { acc += a[j]*b[j]; j += 2 }`, `opt-level=s`: n=32 original -1889913496, rewritten -548047319. |
| M3 | High | `ir_lifter.py:193-201`, `ir_rewrite.py:650-687`, `:1135-1141` | A CRC table global is accepted whatever its mutability, linkage or offset: the pattern skips everything between `=` and the byte array. | `static mut` table regenerated at run time for CRC-32C, O1 to O3 and Os: original 7e1b6067, rewritten f73bb2eb (still IEEE). `weak` table replaced at link: d276412c against 94017b0c. Table at byte offset 4 of a struct: 9f1d6f14 against 94017b0c. |
| M4 | High | `ir_rewrite.py:164-166`, `:1593-1596`, `:1865-1866` | A per-iteration `noalias` scope is read as whole-loop disjointness and the overlap guard is dropped. `adx_mul_acc_u32` reads `b[1]` before storing `acc[0]`, so it needs the guard. | Inlined `mac_limb(&mut *dst.add(i), &*src.add(i), ..)` with `dst = src + 1 limb` (legal: each iteration's two references are disjoint), `opt-level=s`, len=8: original carry 587c76a6, rewritten 5d0b2a93. |
| M5 | High | `ir_rewrite.py:1056-1059`, `:1171-1178` | With a pointer induction variable present, a byte loaded through another base is mapped to offset 0 of that buffer. | hand-written legal IR, n=256: original 36cfe55a, rewritten 94017b0c (the CRC of the other pointer). |
| M6 | High | `ir_rewrite.py:869-877`, `:902-905` | The IR linearity audit calls any power-of-two mask "one bit" and `icmp ne %v, 0` on it linear, so an OR of two bits passes as an XOR. | a loop computing `crc_step ^ 0x12345678 * (bit0(crc) & bit8(crc))` is "proved" to be CRC-32. n=256: original 6f6168cb, rewritten 94017b0c. |

M1 to M4 are on rustc output. M5 and M6 are on hand-written IR that is legal and that
another front end could emit.

### Proof gates that pass a false claim

| # | sev | where | defect | demonstration (my re-run) |
|---|---|---|---|---|
| M7 | High | `proof.py:430-432` | No proved length enters the main fold loop. | With `rk512_lo ^ 1`, `proof.certify()` on a cold cache returns `machine = {bitwuzla: unsat, z3: unsat}`, `antt.axioms = none`. Natively n=128 gives 0x2f6f91b8, expected 0x0d39f5ab, and every longer length is wrong. The same for `rk1024_lo ^ 1` on the 128-byte kernel, first wrong at n=256. |
| M8 | High | `smt_verify.py:1140-1289`, `:1513` | The kernel linearity audit covers six mnemonics. | the `imul` kernel above. |
| M9 | High, mitigated | `smt_verify.py:1208-1219`, `:2053-2098` | Every `mulx` product is a fresh variable; the source operand is read and discarded. The kernel is compared with a transliteration of its own carry recurrence. | `mulx r10d, r12d, [rsi + 4]` changed to `[rsi]`: `verified=True` from both solvers; natively limb 1 is wrong for n ≥ 8. `attestation` rejects it, by the pinned SHA-256 only. Reproduced 3 of 3; a fourth run died with a core dump before printing. |
| M10 | Medium | `proof.py:482-502` | The proof cache is forgeable: its expected content is built from public data and a literal `machine = dict(bitwuzla="unsat", z3="unsat")`. | a hand-written cache file for a never-verified polynomial gives `cache_hit=True` in 0.3 ms with AnTT replay and SMT never called. |
| M11 | Medium | `ir_rewrite.py:483-485`, `proof.py:518-560` | Certification is not on the emission path. `rewrite()` and `embed()` call `synth()` only; `certify()` is reached from `proof.linked()`, a post-link audit. | every E2E run above produced a running binary with no certification. Whether a failure stops a build is the driver's choice. |
| M12 | Medium | `ir_rewrite.py:2503-2521` | Feature gating uses flat sets with no implication closure. | `"+avx2,+vpclmulqdq,...,-avx"` still selects the AVX2 kernels. This rustc expands `-avx` itself, so the exposure is IR from another producer. |

### What the AnTT certificate proves (`antt_cert.py:59-474`)

Encode/decode round trips for 3 to 8 register-form instructions per module; "does not
encode without feature X"; per-instruction flag lemmas (`dec r8`/`dec rcx` keep CF;
`adcx`/`adox`/`mulx`, register forms, keep the other flags); and concrete evaluations
(`sub r8,1` with `r8 = 5`, two `Polynomial.mul` values, two `PmaddOp-apply` values). **There
is no statement about any kernel, loop, memory-operand instruction or equivalence.** The
link to a kernel is a Python check that 2 to 4 encodings occur in a linear sweep of its
bytes, constant pool included. The wrong-constant kernel and the `imul` kernel both pass it.
Several forms the certificate names (`sbb rax, r10`, `mulx r9d, r8d, r10d`,
`adox r8d, r15d`) are in no kernel. Only 4 families tie the code hash to a certificate;
`pclmul_crc32_normal` reuses the reflected certificate, `adx_add_carry_u32` the `mul_acc`
one, the `u8` dot variants the `i8_i8` one.

### Verified solid

- **The kernels' arithmetic.** 4 CRC variants × 37 polynomials (even and degenerate ones
  included) × 314 lengths, against a `PROT_NONE` page and at odd alignment: 92,944 checks,
  0 failures, no over-read. Both reflected kernels match zlib at 2^32+5 and 2^32+4173 bytes.
  The fold constants are derived from the polynomial by `x_pow_mod`, with no per-polynomial
  table.
- **The dot kernels:** 4,120 checks including all -32768 and 255 × -128. `vpmaddwd` is exact
  modulo 2^32 on the inputs the kernels give it and no saturating instruction is used.
- **`sub_borrow_u64`:** n=0, borrow in and out, long borrow chains, `dst == src`, shifted
  overlaps: equal to sequential semantics. Nothing touches CF between the `sbb`s.
- **`mul_acc_u32`:** exact including all-ones operands. It diverges only when `dst[i]` is
  `src[i+1]`, which the run-time guard catches unless M4 applies.
- **Negative controls:** 20 mutations of a CRC loop are all rejected (one flipped table bit,
  a zeroed table, a wrong shift, add for xor, a store, a call, a volatile load, a wrong
  exit test, a stale live-out, a wrong stride, no feature string, a non-x86 triple).
- **Solver plumbing:** both solvers must return unsat; unknown, timeout or exception
  rejects. 16-bit and 64-bit CRCs are never rewritten. Zero trip count, short inputs and
  lengths ≥ 2^60 fall back to the original loop.

## 2.4 `pare_x86_loopsynth` and `pare_inline_vec.py`

Audited by an independent reviewer; reproducers re-run by me
(`target/fable14/logs/verify-loop.log`). **No Critical defect on either live path.** We
could not make `PARE_INLINE_VEC=1` emit a false `dereferenceable` assume from legal Rust,
and could not get LoopSynth to mis-rewrite real rustc IR.

| # | sev | live | where | defect | demonstration (my re-run) |
|---|---|---|---|---|---|
| I1 | High | no: offline API and CLI | `pare_inline_vec.py:255-260`, `:82-98` | A plain-dict slice manifest is not bound to the IR. One from another build is accepted. The digest check runs only when the manifest carries `schema`. | Build 1 is `fn f(s: &[u8])`; build 2 is a legal `unsafe fn f(p: NonNull<u8>, max: usize)`. With build 1's manifest the IR of build 2 gains `"dereferenceable"(ptr %p, i64 %max)` and `load <32 x i8>`. On `"abc\0"` ending at an unmapped page: native returns 3, the Pare output dies with SIGSEGV. |
| S1L | High | not from optimized rustc IR, as far as found | `ir_tv.py:568`, `:627-631`, `:646`, `:678-686` | `scan()` accepts the byte load in the loop latch, so the rewrite can add a read the original never makes. | a two-block loop whose header branch is constant false: `ir_tv.rewrite accepted`; the original returns on an unreadable page, the rewritten is killed by SIGSEGV. |
| S2L | High | no: blocked by SHA pins | `proof.py:290-302`, `:320`; `smt_verify.py:1587-1588` | The machine check is six fixed lengths `(0, 1, 7, 8, 9, 16)`. | an add-carry kernel that drops the tail limbs when there are three or more groups: `verified=True` from both solvers in both alias modes, and the counter lemma too; natively `n=25: dst[24]` is `0xffff...` where 0 is wanted. (The multiply-accumulate half of this reproducer aborted with a core dump in my run.) |
| S3L | High | no: the pinned kernels do not use the form | `smt_verify.py:1000-1017` | The hand-written x86 model drops `index*scale` in `LEA`. | `lea rsi, [rsi + r9*8 + 64]` in the hot loop: `verified=True`; natively n=9 reads `src[9]`. This contradicts `smt_verify.py:8-9`, "Every memory access is strictly in-bounds". |
| S4L | Medium | yes, warm builds | `proof.py:311`, `:320`, `:329-335` | A warm cache hit runs neither AnTT nor SMT, and the receipt can be written without running them. The key omits `antt_cert.py`, the model, the checker binaries and the solver versions. | with the checkers unusable, a receipt written by hand makes a fresh `certify()` return `cache_hit=True, machine = {unsat, unsat}`. |
| I2 | Medium | yes, reporting | `pare_inline_vec.py:145-153`, `:837` | The per-assume `proved_unsat` is site-independent arithmetic with the memory extent as a premise. | `_slice_proof(size, timeout)` takes no function, pointer, MIR or IR. Eight sites in eight functions share one digest per element size. Without the premise `valid_bytes >= len*size` the query is `sat`. |
| S5L | Medium | claim | `antt_cert.py:54-236`, `:239-402`, `:525-536` | The certificate covers a few register-form encodings and four flag facts. | see the table below. |
| S6L | Medium | claim | `proof.py:64-103`; `ir_tv.py:454`, `:673` | The per-site "induction, bounds, exits and addressing" proof is one generic lemma, proved once per process and attached to every site. | three different loops carry the same `smt2_sha256`. |
| S7L | Medium | yes, fails closed | `proof.py:41-53`; `smt_verify.py:284-292`, `:401-442`; `pare_inline_vec.py:112-118` | Solvers run inside the rustc wrapper or linker process with no isolation. | a SIGSEGV injected into the Bitwuzla call kills the process that called `ir_tv.rewrite()`. A crash cannot produce a verdict; it fails the build. |
| S8L | Low | no: `cli.py scan`, bench | `detector.py:412-512` | The detector is substring matching and guesses predicates. | |

**What stands behind a `dereferenceable` assume on the live path.** The pointer and length
are bound by LLVM debug records from a private `-Cdebuginfo=2` build, not by name or
position: a DWARF argument of type `&[T]` or `&str` with a size-checked primitive element,
exactly two `#dbg_value` fragments `(0,64)` and `(64,64)`, both operands IR parameters `i`
and `i+1` with `nonnull noundef`, `align >= size`, `noalias`; or, for a field, two
`!noundef` loads at offsets `k` and `k+8` from a `noalias dereferenceable` `self`, in a
function with no store and no call. MIR only corroborates (same path, receiver, span, type
string, no later assignment). **The extent itself is assumed, not derived: it is Rust's
validity invariant for a reference.** The SMT query shows only that `len * size` does not
wrap. That is the same premise rustc uses for `dereferenceable(N)` on sized references, and
it is an honest basis. "MIR-proven" and `proved_unsat` say more than that. One consequence:
source-level undefined behaviour that rustc's output happens to tolerate (an over-long
`from_raw_parts`) now faults.

**What the LoopSynth AnTT certificate proves.** Encode/decode round trips for 7 ADX/BMI2 and
9 AVX2/BMI1 register-form instructions; four flag facts for every `CpuModel` and `Regs`
(`adcx r8,r15` keeps OF, `adox r15,r11` keeps CF, `mulx r9,r8,r10` keeps CF and OF,
`dec rdx` keeps CF) and one three-instruction composition; six "does not encode without the
feature" facts. The AVX2 module has no statement about behaviour at all.

| kernel | decoded instructions | with an encoding lemma | memory-operand instructions with any lemma |
|---|---:|---:|---:|
| `adx_mul_acc` | 76 | 9 | 0 of 32 |
| `adx_add_carry` | 61 | 1 (`dec rdx`) | 0 of 32 |
| AVX2 find-first | 46 | 8 | 0 of 11 |
| AVX2 all-match | 46 | 7 | 0 of 11 |

`mulx r9,r8,r10` appears in no kernel, and `dec_preserves_cf` is about `rdx` where the
multiply-accumulate kernel uses `rcx`. **The gap to an end-to-end theorem** is everything
but the encodings: no statement about a memory operand, a sum, a product, a carry value, a
branch, the loop, the ABI or the result. Functional correctness rests on a separate
hand-written Python x86 model (wrong for `LEA`, S3L) at six or seven fixed lengths, generic
arithmetic lemmas, pinned SHA-256 values and tests. `docs/iter13_loopsynth_e2e_report.md:103`
says this. `__init__.py:15-20` and the docstring of `smt_verify.py` do not.

Verified solid, inline-vec: no fact was attached to a raw pointer plus length, `NonNull`,
`&u8` plus count, `*const [u8]`, `Option<&[u8]>`, `&Vec<u8>`, a newtype around a slice,
`&[[u8;4]]`, `&[()]`, a generic `&[E]`, an `extern "C"` slice, `Vec`/`Option`/union fields,
interior sub-slices, shadowed names, or macro-generated same-name functions. An argument
pair that LLVM's dead-argument elimination made look like a slice was rejected (the two
fragments belong to two variables). Through the real wrapper with `PARE_INLINE_VEC=1`:
56,844 calls on slices ending at a `PROT_NONE` page, checksum identical to plain rustc.

Verified solid, LoopSynth: 39 hand-mutated loops, 38 rejected (the one acceptance is S1L);
8 multi-lane mutants of real rustc IR all rejected; about 39,000 native differential checks
of original against rewritten IR including shifted overlaps and guard pages, 0 mismatches;
the pinned kernels called directly, 36,686 checks, 0 mismatches. Both solvers must return
unsat on every acceptance path; unknown, timeout and exceptions reject.

## 2.5 What the certificates outside `pare-x86opt` have in common

Three components ship files called AnTT certificates (`pare_x86_cegis_vec`,
`pare_x86_math_synth`, `pare_x86_loopsynth`). Read as theorems, all three say the same kind
of thing: these bytes are the encoding of that register-form instruction, and
that instruction leaves that flag alone. None mentions a kernel's bytes as a whole, a memory
operand, a loop or a result, and where a kernel is tied to a certificate it is by a SHA-256
pinned in Python. `axioms: none` is true of them and is not the claim a reader takes from
"AnTT-certified kernel". The only theorems in this tree that state an equivalence of two
machine-code sequences against the model are `pare-x86opt`'s, and the only one that states
a loop is `loop_theorem.py`'s, with the limits of 2.1.

## 2.6 Defect and trusted-base table

Genuine defects first, trusted-base limits after. "Re-run" is what my own run of the
reproducer showed.

### Critical: wrong code on rustc output

| id | component | file:line | defect | counterexample | re-run |
|---|---|---|---|---|---|
| M1 | math_synth | `ir_rewrite.py:2019-2039`, `:2313` | dot product: GEP element size never related to load width | `&[[u8;2]]` zip loop at `opt-level=s`, n=32: 59177 becomes 13223; sliding `i16` loop at O3 reads past the buffer (SIGSEGV on a guard page) | confirmed |
| M2 | math_synth | `ir_rewrite.py:2026-2031`, `:2114` | dot product: index variable never tied to the trip counter | `j += 2` loop at `opt-level=s`, n=32: -1889913496 becomes -548047319 | confirmed |

### High: wrong code on unusual but legal input

| id | component | file:line | defect | counterexample | re-run |
|---|---|---|---|---|---|
| M3 | math_synth | `ir_lifter.py:193-201`, `ir_rewrite.py:650-687` | CRC table accepted whatever its mutability, linkage or offset | `static mut` table changed to CRC-32C at run time: 7e1b6067 becomes f73bb2eb | confirmed |
| M4 | math_synth | `ir_rewrite.py:164-166`, `:1593-1596`, `:1865-1866` | per-iteration `noalias` scope read as whole-loop disjointness; overlap guard dropped | `mul_acc` with `dst = src + 1 limb`, len=8: carry 587c76a6 becomes 5d0b2a93 | confirmed |
| M5 | math_synth | `ir_rewrite.py:1056-1059`, `:1171-1178` | CRC taken over the wrong buffer | legal IR, n=256: 36cfe55a becomes 94017b0c | confirmed |
| M6 | math_synth | `ir_rewrite.py:869-877`, `:902-905` | IR linearity audit accepts a product of two bits | n=256: 6f6168cb becomes 94017b0c | confirmed |
| S1L | loopsynth | `ir_tv.py:568`, `:627-631`, `:646`, `:678-686` | `scan()` accepts a byte load in the latch: the rewrite adds a read | original returns on an unreadable page, rewritten SIGSEGV. Hand-written IR; not reached from optimized rustc IR as far as found | confirmed |
| I1 | inline_vec | `pare_inline_vec.py:255-260`, `:82-98` | a plain-dict manifest from another build is accepted | native 3, Pare output SIGSEGV. Offline API and CLI only | confirmed |

### High: a proof gate that passes a false claim

| id | component | file:line | defect | demonstration | re-run |
|---|---|---|---|---|---|
| M7 | math_synth | `proof.py:430-432` | no proved length enters the CRC fold loop | wrong `rk512` passes `proof.certify()`; wrong from n=128 | confirmed |
| M8 | math_synth | `smt_verify.py:1140-1289`, `:1513` | linearity audit covers six mnemonics | `imul` kernel "verified" by the GF(2) argument | confirmed |
| M9 | math_synth | `smt_verify.py:1208-1219`, `:2053-2098` | `mulx` products are fresh variables | wrong multiplicand limb "verified"; stopped by SHA pin only | confirmed, 3 of 4 runs (one core dump) |
| C1 | cegis_vec | `smt_verify.py:878-889`, `:953` | scratch and YMM registers start as 0 | leaf without `xor eax,eax` certified | confirmed |
| C2 | cegis_vec | `smt_verify.py:990-995`, `:1002-1014` | table index modelled as `index & 0xFF` | scaled index certified, copies the quote | confirmed |
| C3 | cegis_vec | `smt_verify.py:1141-1164` | memory operands always one byte wide | `word ptr` load certified in bounds, faults | confirmed |
| C4 | cegis_vec | `smt_verify.py:864-865`, `:1220` | two concrete bases; `VMOVDQA` as `VMOVDQU` | aligned load certified, faults unaligned | confirmed |
| S2L | loopsynth | `proof.py:290-302`, `:320`; `smt_verify.py:1587-1588` | machine check is six fixed lengths | kernel dropping tail limbs "verified" | confirmed for add-carry (the mul-acc half aborted with a core dump) |
| S3L | loopsynth | `smt_verify.py:1000-1017` | x86 model drops `index*scale` in `LEA` | out-of-bounds kernel "verified" | confirmed |

### Medium

| id | component | file:line | defect | re-run |
|---|---|---|---|---|
| P1, P2 | model_engine | `bitwise_prover.py`, `test_pare_x86_model_engine.py:127-209` | "77/77" is 65/72 on the merged store; 6 of 42 tests fail | confirmed |
| P4, P5, P6 | model_engine | `bitwise_prover.py:2306-2315`, `:2019-2022`; `antt_runner.py:145-231` | vacuous trap test; axiom reads as admitted in the first pass; megabytes through a pipe | confirmed |
| S1, S2 | **x86opt (mine)** | `tools/pare_x86opt/antt.py` (Iter 12/13) | verdict line matched by prefix; axiom of a dependency not looked for | fixed, with a test |
| L1, L2 | model_engine | `loop_theorem.py:1236`, `:1372`, `:185-191` | loop theorem fixed to absolute RIP; requires `CR0.AM = 0` | by reading and by the generated statement |
| M10, C8, S4L | math_synth, cegis_vec, loopsynth | `proof.py:482-502`; `ir_rewrite.py:49-51`; `proof.py:311-335` | proof caches accepted without re-proving; receipts forgeable | confirmed |
| M11 | math_synth | `ir_rewrite.py:483-485`, `proof.py:518-560` | certification not on the emission path | confirmed |
| M12 | math_synth | `ir_rewrite.py:2503-2521` | feature sets without implication closure | confirmed |
| C5, S7L | cegis_vec, loopsynth, inline_vec | `proof.py:78`; `smt_verify.py:284-442`; `pare_inline_vec.py:112-118` | solver crashes in-process (reported at 1 in 4 for one CEGIS leaf); no isolation | S7L confirmed. C5's stress script was not re-run by me (it is the suspected cause of the VM restart, section 3), but C5 reproduced by itself: in my re-run of the shipped-leaf check a `scan_and_copy` leaf with a 256-entry table killed Bitwuzla with signal 11 in `check_unsat`. Two more spontaneous core dumps in my re-runs of other reproducers |
| C6, C7 | cegis_vec | `ir_lift.py:1031-1243`; `smt_verify.py:1525` | sampling lifter in the census; bounded lengths in the standalone verifier | confirmed |
| I2, S6L | inline_vec, loopsynth | `pare_inline_vec.py:145-153`; `proof.py:64-103` | "per-site proof" is one site-independent lemma | confirmed |
| P3 | model_engine | `bitwise_prover.py:1062-1169`, `:517-688` | lemma library fitted to the Train refusals | by reading |

### Trusted base, stated plainly (not defects)

| what | where it bites |
|---|---|
| **The statement.** `trees.py`'s generators, `antt.theorem`, `memory/Prelude.antt`; `resolve`, `step`, `rawStep`, `rest`, `ProgEq`. | every `pare-x86opt` certificate |
| **AnTT's elaborator** decides what term a text means; no second program checks that. The main kernel has had false statements checked in its history (AnTT's own overview counts them). | every certificate; `trees` certificates are re-checked by the proved kernel, the four older strategies are not yet (1.4) |
| **Native arithmetic** (`--allow-native-ext nat`) | every certificate |
| **The checker's cache** is taken on trust by `antt check` | the four older strategies; not `trees`, which re-checks in a fresh folder |
| **The certificate store** is trusted to be intact; a hit skips the checker. `test_committed_certificates_hold` re-proves all of it. | warm builds |
| **State at a fault** is compared in no theorem. | every memory certificate |
| **Undefined results shared between the two sides** | `bisim` certificates (1.1) |
| **Iter 13's memory premises:** one sequential memory, flat stable translation, user mode, alignment of stack slots from the ABI, the engine's frame analysis | `memory` certificates, unchanged |
| **The solvers' x86 models are hand-written Python**, one per component, each given to both solvers. Found wrong: LoopSynth's `LEA` (S3L), CEGIS's register initial state, table index, operand width and alignment (C1 to C4), math_synth's `mulx` and its mnemonic list (M8, M9). `pare-x86opt`'s own model is in the same position; it differs in that nothing is applied on its word alone. | cegis_vec, math_synth, loopsynth: the solvers are the only semantic check there |
| **Bounded lengths.** Every kernel proof outside `loop_theorem.py` is at fixed lengths; none is an induction. | cegis_vec (32), math_synth (to 129), loopsynth (to 16 limbs / 65 bytes) |
| **Rust's validity invariant for references** is the whole basis of a `dereferenceable` assume. | inline_vec |
| **Over-read inside a page** | cegis_vec scans |
| **The loop theorem's world:** no faults, one resolution of choices, code not fetched, two loop bodies of a 250-byte kernel | `loop_theorem.py` (2.1) |

### Verified solid

| what | evidence |
|---|---|
| The two statement shapes of `bitwise_prover.py` | read line by line; 0 false accepts in 18 + 26 wrong rewrites put to the model |
| `pare-x86opt` certificates | 488 re-checked after the acceptance fix; 105 tests pass |
| The math kernels as shipped | 92,944 CRC checks, 4,120 dot checks, borrow and multiply-accumulate against sequential semantics, lengths above 2^32 |
| CEGIS live path on rustc IR | 13 sites × lengths, alignments, overlaps, 4,300 guard-page offsets; 26 shapes refused |
| LoopSynth live path on rustc IR | 39,000 native differential checks; 38 of 39 mutants rejected |
| `PARE_INLINE_VEC=1` on legal Rust | 56,844 calls at a `PROT_NONE` boundary; no fact attached to 20 non-slice shapes |
| The loop theorem's induction and arithmetic | checks with `axioms: none`; read in full |
| Solver plumbing everywhere | both must say unsat; unknown, timeout, exception reject |

---

# 3. Where the environment differed from the brief, and what I touched

- **"77/77" and "42/42 PASS" do not hold on the merged base** (P1, P2).
- **"In Iter 13, 125 solver-proved rewrites were still refused"**: correct, 72 distinct
  kernels. Now 10 and 5.
- **`target/release` held only `pare-tools/llc`.** `cargo build --release --locked` was
  needed before any test could assemble anything.
- **The WSL VM restarted once during the session, at about 07:14, and the audit probably
  caused it.** The reviewer of `pare_x86_cegis_vec` had started a solver crash-rate script
  a minute earlier whose second configuration set `RLIMIT_STACK` to unlimited, and believes
  that script is the cause; it cannot be proved. **Every process in the distro died with
  it, the other track's builds in `wt-iter14-astra-math-auto` included.** They were seen
  running again afterwards. The script now caps its children at 8 GiB with a finite stack,
  and I did not re-run it. Nothing of this track was lost: every scratch file is under the
  worktree's ignored `target/`. Before that, the load average had been between 3 and 27
  from the other track's builds, which is why compile times were measured again afterwards.
- **Two solver-driven reproducers died with a core dump once each in my re-runs** (M9, S2L)
  and succeeded when run again. The intermittent solver crash noted in Iter 13 is still in
  the tree. It fails closed.
- **Split hygiene.** Only Train-50 crates were built, run or read. One disclosure, the same
  as in Iter 13: a plain `ls` of `/home/micah/work/pare-ood` (not recursive) printed the
  names of its entries, the validation and sealed directories among them. Nothing inside
  any of them was listed, read or built. The reviewers were told not to list that
  directory.
- **Files.** Edited: `tools/pare_x86opt/antt.py`, `x86.py`, `tools/test_pare_x86opt.py`,
  `certs/x86opt_certs.json`. New: `tools/pare_x86opt/trees.py`, this report. Nothing under
  `tools/pare_x86_model_engine`, `tools/pare_x86_cegis_vec`, `tools/pare_x86_math_synth`,
  `tools/pare_x86_loopsynth`, `tools/pare_inline_vec.py`, `tools/pare_llvm_driver.py` or
  `src/bin` was touched. `trees.py` imports `pare_x86_model_engine.bitwise_prover` and
  `antt_runner` read-only. Scratch, build and bench directories and all reproducers are
  under `target/fable14/`.

# 4. Reproducing

```
cargo build --release --locked
python3 tools/test_pare_x86opt.py
python3 tools/pare_x86opt_certs.py summary
PARE_BENCH_X86OPT_ENV="PARE_CACHE=<dir> PARE_X86OPT_COMMITTED=0" \
  python3 benchmarks/x86opt_bench.py build --arms native,noop,roundtrip,x86opt
python3 benchmarks/x86opt_bench.py ir --arms native,noop,roundtrip,x86opt --out ir.json
python3 benchmarks/x86opt_bench.py status
```

| variable | default | meaning |
|---|---|---|
| `PARE_X86OPT_TREES` | `1` | `0`: only the four Iter-13 strategies and the memory library certify |

Reproducers for Part 2: `target/fable14/audit-math/`, `audit-loop/`, `audit-cegis/`, each
run as `bash <script>`; my re-runs are in `target/fable14/logs/verify-*.log`.

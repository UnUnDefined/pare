# Tier A: the whole of `adx_add_carry`, proved over its 250 machine-code bytes

Branch `feat/cleanup-tierA-adx-theorem`, checked on 2026-12-21 with AnTT build `84206f36` and
`x86-model` at `3237c14`.

| | |
|---|---|
| Theorem | `PareLoopEngine.AdxAddCarryFull.adx_add_carry_full_correct` |
| Bytes covered | **250 / 250**, 61 instructions, entry to each of the three `ret`s |
| Code SHA-256 (`synth_adx_add_carry(unroll=8)`) | `52b3cab28eb67754265630401589fdbd0ab61c3df25442e65a00b5c3faee807a` |
| Statement SHA-256 (`antt-core --hashes`) | `cc453dad5b3d260ebf3adb6e3a79f7be3009e732f559a7a3835848b0fa3bcf5a` |
| Meaning SHA-256 (statement and all 11,498 definitions under it) | `448ec9d757eaf2b10c2702966d916ae1b4d670b567afd6925cd4a5858b7270b0` |
| `antt check` | 325 admitted, 0 rejected, 0 with holes |
| `antt-core --allow-native-ext nat --hashes` | passed, `axioms: none` |
| Time, one thread | 1.9 s and 4.6 s; 5.0 s and 13.6 s with the machine under load |

`antt-core`'s hash of a statement covers the other definitions by name only: with other bytes in
`kernelBytes` it would stay the same. The meaning hash is one SHA-256 over the hash lines that
`antt-core` prints for everything the statement mentions, including the 250 bytes, the hypotheses,
the run semantics, and the decoder and instruction semantics of `x86-model`. The tests pin both.

## What it says

`adx_add_carry(dst = RDI, src = RSI, len = RDX, carryIn = RCX)`, loaded at any address and called
with a return address on the stack, runs to its `ret` without a fault. It adds the `len`-limb number
at `src` and the carry-in to the one at `dst`, leaves the carry-out (0 or 1) in RAX, and returns to
the caller. RSP is 8 higher, the callee-saved registers, DF and all other processor state in `rest`
are as before, and no byte outside `[dst, dst + 8 * len)` has changed.

There is one theorem for every `len`: 0, 1 to 7, a multiple of 8, and a multiple of 8 with a rest.
`limbsVal mem p n` is the value of the `n` little-endian 64-bit limbs at `p`.

```
pub adx_add_carry_full_correct :
    (base : Bits 64) (w : World) (c : CpuModel) (t : Nat) (mem0 : Contents) (r0 : Regs)
    (len dst src carryIn sp : Nat) (retAddr : Bits 64)
    -- the processor state: 64-bit mode, and the kernel at `base`
    → Flat64 r0
    → BitVec.toNat base + 250 < 140737488355328
    → r0.rip ≡ base
    -- the arguments, by the System V calling convention
    → Table.get r0.gpr rdi ≡ dst # 64
    → Table.get r0.gpr rsi ≡ src # 64
    → Table.get r0.gpr rdx ≡ len # 64
    → Table.get r0.gpr rcx ≡ carryIn # 64
    → carryIn < 2
    -- the operands: aligned, mapped, and `dst` at or below `src`, or wholly above it
    → Operands w dst src len
    → NoClobber dst src len
    -- the return address: aligned, mapped, not inside `dst`, and canonical
    → Table.get r0.gpr rsp ≡ sp # 64
    → ValidQwordAddr sp
    → Readable8 w sp
    → SlotApart dst len sp
    → read64 mem0 sp ≡ retAddr
    → ValidCodeAddr (BitVec.toNat retAddr)
    → (rf : Regs) × (memf : Contents) × (tf : Nat)
      × Reach (kernelCode base) w c (FlatOutcome.ok r0 mem0 t) (FlatOutcome.ok rf memf tf)
      -- the sum
      × (limbsVal memf dst len + BitVec.toNat (Table.get rf.gpr rax) * (2 ^ (64 * len))
          ≡ limbsVal mem0 dst len + limbsVal mem0 src len + carryIn)
      × ((BitVec.toNat (Table.get rf.gpr rax) ≡ 0) ⊎ (BitVec.toNat (Table.get rf.gpr rax) ≡ 1))
      -- the return
      × (rf.rip ≡ retAddr)
      × (Table.get rf.gpr rsp ≡ Table.get r0.gpr rsp + 8 # 64)
      -- what the caller may rely on
      × (Table.get rf.gpr rbx ≡ Table.get r0.gpr rbx)
      × (Table.get rf.gpr rbp ≡ Table.get r0.gpr rbp)
      × (Table.get rf.gpr r12 ≡ Table.get r0.gpr r12)
      × (Table.get rf.gpr r13 ≡ Table.get r0.gpr r13)
      × (Table.get rf.gpr r14 ≡ Table.get r0.gpr r14)
      × (Table.get rf.gpr r15 ≡ Table.get r0.gpr r15)
      × (rf.flags.df ≡ r0.flags.df)
      × (rest rf ≡ rest r0)
      × ((a : PAddr) → ((a < dst) ⊎ (dst + 8 * len ≤ a)) → Table.get memf a ≡ Table.get mem0 a)
```

The definitions it uses:

```
abbrev pub Flat64 : (r : Regs) → Type 0
Flat64 r =
    (Regs-mode r ≡ Mode.long64)
    × (r.cr4.la57 ≡ false)
    × (r.cr4.lass ≡ false)
    × (Regs-ignoresTags r ≡ false)
    × (Regs-shadowActive r ≡ false)

abbrev pub Operands : (w : World) (d s n : Nat) → Type 0
Operands w d s n =
    (d % 8 ≡ 0) × (s % 8 ≡ 0) × (d + 8 * n < 140737488355328) × (s + 8 * n < 140737488355328)
    × ((a : Nat) → d ≤ a → a < d + 8 * n → w.readable a ≡ true)
    × ((a : Nat) → d ≤ a → a < d + 8 * n → w.writable a ≡ true)
    × ((a : Nat) → s ≤ a → a < s + 8 * n → w.readable a ≡ true)

abbrev pub NoClobber : (d s n : Nat) → Type 0
NoClobber d s n = (d ≤ s) ⊎ (s + 8 * n ≤ d)

abbrev pub SlotApart : (d n sp : Nat) → Type 0
SlotApart d n sp = (sp + 8 ≤ d) ⊎ (d + 8 * n ≤ sp)

abbrev pub ValidQwordAddr : (a : Nat) → Type 0
ValidQwordAddr a = (a % 8 ≡ 0) × (a + 8 < 140737488355328)

abbrev pub Readable8 : (w : World) (a : Nat) → Type 0
Readable8 w a = (k : Nat) → k < 8 → w.readable (a + k) ≡ true

abbrev pub ValidCodeAddr : (a : Nat) → Type 0
ValidCodeAddr a = a < 140737488355328

unfoldable pub limbsVal : Contents → PAddr → Nat → Nat
limbsVal mem base zero = 0
limbsVal mem base (suc k) = BitVec.toNat (read64 mem base) + 18446744073709551616 * limbsVal mem (base + 8) k
```

`Reach code w c a b` says that some number of steps takes state `a` to state `b`. One step takes RIP,
gives the bytes from `RIP - base` on to the model's decoder, and runs the instruction that comes out
through `X86.Insn.Instr.dispatch`. The decoder says where an instruction ends and the model's RIP
says which is next, so no path through the code is assembled by hand.

## How it answers the four items

- **L1, load address.** `base` is a variable. Both loop theorems lost their literal RIPs too.
- **L7, the glue.** All 91 bytes outside the loops are in the theorem. The kernel differs from the
  description in the brief: it has no spills, and it returns from three places (`0x0d`, `0xf0`, `0xf9`).
- **Whole function.** The generated module `KernelCode` has, for each of the 61 instructions, a proof
  that `X86.Decode.Encodable.decodeBytes` gives it (`dec_XX`) and that it stands at its offset
  (`at_XX`). `verify_specs_match_loopsynth()` and `verify_layout_matches_loopsynth()` compare all 250
  bytes with the live synthesizer output before anything is checked.
- **L3, execution world.** The `World` is a variable. It answers every choice that the manuals leave
  open and gives every undefined value, by arbitrary functions of a request counter, so two requests
  may get different answers. The bound that comes with an undefined value is not relied on. It also
  says which bytes are mapped; any access to another byte is a fault. The processor model `c` is a
  variable as well.

## Where it differs from what was asked

- **The bound on `base` is `base + 250 < 2^47`; the brief had `2^64`.** With `2^64` the statement would
  be false: the model, like the processor, faults on a branch to a non-canonical address.
  Canonical addresses in the upper half (kernel space) are not covered.
- **Overlap is covered in part, which is more than asked.** `NoClobber` admits `dst == src`, and any
  overlap with `dst` below `src`. An overlap with `dst` above `src` is not covered, and there the
  result is not the sum in general.
- **The carry-in.** The theorem is for `carryIn < 2`. The code takes any nonzero RCX as 1; the lemma
  `kernel_runs` has that for every 64-bit RCX.

## What is still assumed

Hypotheses, which a caller has to meet:

1. 64-bit mode, four-level paging addresses (CR4.LA57 = 0), CR4.LASS = 0, no address tagging (LAM, UAI), and
   no active shadow stack. A process with CET shadow stacks switched on is outside the theorem.
2. `dst`, `src` and the stack slot are 8-aligned and below 2^47, also when `len = 0`. The hardware
   needs no alignment here unless alignment checking is on.
3. `dst` is mapped for reading and writing, `src` and the stack slot for reading.
4. The stack slot is outside `dst`, and the return address is below 2^47.

Limits of the execution model, which no hypothesis shows:

5. **The code is a fixed list of bytes.** It is decoded by the model at each RIP and is not fetched
   from memory. Nothing is said about execute permission, or about a `dst` that overlaps the code.
6. **Memory is flat.** A linear address is its own physical address. There is no paging, no page
   fault inside the mapped bytes, no second processor, and no store-buffer effect.
7. **Nothing interrupts the function:** no interrupts, single-step traps, or breakpoints.
8. **The instruction set is fixed** to the 64-bit baseline with ADX and CMOV. That the processor has
   ADX is for the caller to check.

Not claimed: the arithmetic flags after the return (only DF is), the other caller-saved registers
(the code changes RCX, RDX, RSI, RDI, R8 and R9), and timing.

## What is trusted

- That `x86-model` describes the processor. This proof is no evidence for that.
- `antt-core`: its proved kernel and what `core-checker.md` lists. That includes the native `nat`
  extension, which gave answers for 6,591 of the 15,574 items the proof rests on.
- The run semantics in `LoopPrelude.antt` (`runFlat`) and `CodeRun.antt` (`stepCode`), about 60 lines
  written for this proof. They are part of the statement, so read them.
- The Python comparison of the 250 bytes with `synth_adx_add_carry(unroll=8)`, and whoever later
  puts those bytes into a binary. The theorem is about these bytes and no others.

## Checks that it is not empty

- `Example.antt` applies the theorem to a real call (11 limbs, carry-in 1, code at `0x401000`), so
  the hypotheses can all hold at once.
- Eight mutated kernels are refused. In each one the changed bytes decode as claimed and all shared
  lemmas still hold; `AdxAddCarryFull` is what fails.

| trap | change |
|---|---|
| `nop_for_neg_rcx_at_22` | the first `neg rcx` becomes a 3-byte `nop`: the carry-in is lost |
| `neg_rcx_deleted_at_c9` | the second `neg rcx` is cut out |
| `adox_for_adcx_in_bridge_at_bb` | the bridge reads OF where the carry is in CF |
| `and_3_for_and_7_at_11` | wrong number of limbs left over |
| `je_one_byte_short_at_1c` | a branch into the middle of an instruction |
| `sete_for_setne_at_f6` | the carry-out is inverted |
| `inc_for_dec_in_loop8_at_ad` | the 8-limb loop counts up |
| `wrong_stride_in_tail_at_dc` | `dst` moves by 16 per limb |

A refusal shows that the proof depends on those bytes. It does not prove the mutated kernel wrong.
`neg_rcx_deleted_at_c9` is the weakest of them: it moves all later code, so the proof already fails to
find its instructions at their offsets.

## The two loops on their own

Both hold for any load address and any count. Same checkers, `axioms: none`, 0 holes.

| loop | bytes | `loop_correct_all_n` |
|---|---|---|
| 8 limbs, `0x30` to `0xb5` | 134 | `83febfe102fba0605edb7d065bcff44651c6515270e4ba132593c10aa2d5c0ad` |
| 1 limb, `0xcc` to `0xe4` | 25 | `52e29d1ea6c7f41e2b549aa8f5585905dd68327c2a0c9a2c18641cc3cc4ce1f7` |

These replace the older statements at fixed RIPs, so hashes quoted in earlier reports no longer apply.

## Files and how to run it

All in `tools/pare_x86_model_engine/`. `bitwise_prover.py` is unchanged and the pins of
`pare_x86opt/trees.py` hold.

| file | what it has |
|---|---|
| `antt/LoopPrelude.antt` | the world, `runFlat`, memory laws, one step of `mov`, `adcx`, `lea`, `dec`, `jcc` |
| `antt/GlueSteps.antt` | one step of `test`, `xor`, `and`, `shr`, `neg`, `nop`, `setcc`, `ret` and others |
| `antt/CodeRun.antt` | bytes at a load address, `stepCode`, `Reach` |
| `antt/CarryLoop.antt` | the carry chain, its sum and frame, and a loop of any stride |
| `antt/AdxAddCarryFull.antt` | the blocks of the kernel and the theorem |
| `antt/Example.antt` | one concrete call |
| `code_layout.py`, `full_theorem.py`, `loop_theorem.py` | layout, generated modules, certification, traps |

```
python3 -B tools/test_pare_x86_model_engine.py                          # all 54 tests
python3 -B tools/test_pare_x86_model_engine.py TestWholeFunctionTheorem # this theorem and its traps
```

```python
from pare_x86_model_engine import certify_adx_add_carry_full   # with tools/ on sys.path
print(certify_adx_add_carry_full())
```

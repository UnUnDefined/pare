# Batch 2, Track 1: more vector instructions for `pare_opt_x86_ext`

Branch `feat/b2-ext-isa`, based on `wave-d-complete` (`9abe5ac`). Not pushed. Changed: `machine.py`, `meaning.py`. New: `tools/test_pare_opt_x86_ext_isa.py`, this report.

## Result

| | |
|---|---|
| Mnemonics with a formula | 374 -> **415**, and 16 shifts that only knew immediates now also take a count from a register or memory |
| Compared with the processor | 424 forms, **853,350 runs, 0 differences** (at least 2,000 per form), and all 65,536 products of GF(2^8) |
| Compared with x86-model (AnTT) | 294 lines, 1,176 states, **all agree**; 294 of 294 claims with one wrong bit refused |
| Compared with a second definition, for all inputs | 544 lines, **both solvers prove all of them** |
| Wrong definitions | Bitwuzla and Z3 both answer `sat` on 544 of 544 one-bit mutants and 56 of 56 plausible mistakes |
| 27 loops compiled by LLVM, same contracts, old and new version | **8 -> 21 planned with all proofs**, none lost |
| 12 loops in the new test | All planned and proved, 373,164 calls with the same result as rustc's code |
| Existing suite and new suite | 2 rounds each, 16 and 45 tests, **no failure** (1 skipped: x86-model has no memory for masked moves) |

- **The brief is partly out of date.** Most of the list already had formulas: the shifts with a count per lane, all blends, compares, minimum and maximum, `vpmovmskb`, `vmovmskps/pd`, `vshufps/pd`, `vunpck*`, the multiplications, `vpabs*` and `vgf2p8affineqb`. They are now checked like the new ones.
- **"Vector shift by a register" was `vpsllw ymm, ymm, xmm` and its family**, one count for all lanes, and not `vpsllvd`.
- **I did not measure how many of the 12 Val-2 loops come back.** That needs the Val-2 blocks, and I did not open them again. All three reasons for refusal (shift by a register, `vgf2p8mulb`, `vinsertps`) are gone. A loop can still fail for a later reason.

## What is new

| Instructions | What to know |
|---|---|
| `VPSLL/SRL W/D/Q`, `VPSRA W/D`, and the forms without VEX, count in xmm or memory | The count is the lower 64 bits, without a sign. From the element's width on: zeros, or copies of the sign. |
| `VGF2P8MULB` | Modulo 0x11B |
| `VINSERTPS`, `VEXTRACTPS` | With memory, bits 7:6 of the immediate mean nothing |
| `VPERMILPS/PD` | Immediate and variable. The variable `pd` form uses bit 1, not bit 0. |
| `VPSIGNB/W/D` | |
| `VPMASKMOVD/Q`, `VMASKMOVPS/PD` | See limits |
| `VMOVSD` | All forms. Before, only loads. |
| `VMOVDDUP`, `VMOVHLPS`, `VMOVLPS/LPD/HPS/HPD` | |
| `VHADDPS/PD`, `VHSUBPS/PD` | Float results are the same uninterpreted IEEE functions as before |
| `VFMSUB`, `VFNMADD`, `VFNMSUB`, three orders, PS and PD | See limits |

The rows after `VPMASKMOV` were not in the brief. I looked at which instructions in LLVM's code for ordinary loops had no formula, and `vhaddps`, `vmovddup`, `vfnmadd` and `vmovlps` were among the most frequent.

## Checks for each group

CPU: forms and runs on the i9-14900K, xmm and ymm, register and memory. x86-model: lines, with 4 states each. Solvers: lines, and the different questions left after identical lanes are merged.

| Group | CPU forms | CPU runs | x86-model lines | Solver lines | Questions |
|---|---|---|---|---|---|
| Shift, count per lane | 20 | 40,360 | 10 | 20 | 8 |
| Shift, one count | 72 | 146,032 | 80 | 104 | 84 |
| GFNI | 9 | 18,018 | 9 | 17 | 516 |
| Blends | 28 | 57,048 | 30 | 60 | 7 |
| Compare, sign masks | 38 | 76,076 | 22 | 38 | 17 |
| Minimum, maximum | 48 | 96,096 | 24 | 48 | 13 |
| `vinsertps`, `vextractps` | 5 | 10,320 | 13 | 21 | 3 |
| `vshufps/pd`, `vpermilps/pd` with immediates | 16 | 33,024 | 24 | 48 | 2 |
| Unpack, variable `vpermil`, half moves | 40 | 80,080 | 16 | 40 | 5 |
| Multiply, absolute value, sign | 44 | 88,088 | 22 | 44 | 15 |
| Masked moves | 16 | 32,032 | none | 16 | 7 |
| Horizontal add, subtract | 16 | 32,032 | 8 | 16 | 7 |
| Fused multiply, other signs | 72 | 144,144 | 36 | 72 | 10 |
| **All** | **424** | **853,350** | **294** | **544** | **694** |

- **Inputs:** random, with counts 0, 1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 255, 0xffffffff, 2^32 and 2^63 for every shift. Every form with an immediate runs with all 256 of them. The exception is `vgf2p8affineqb` with 16, where it is only added to the result. The full 256 bits of the destination are compared, so an xmm form that leaves the upper half alone would fail.
- **Second definition:** written separately from Intel's pseudocode, in the test file. The solvers prove it equal to `machine.py` for all registers and all memory. `vgf2p8mulb` is split into the 256 values of one byte.
- **Control on the CPU:** with one bit turned over in the formula, all 424 forms are noticed.
- **x86-model reads no memory here.** The memory forms, and so all masked moves, rest on the processor and the solvers.
- **Plausible mistakes** include: count modulo the width, a 32-bit count, polynomial 0x11D, zeros before the insert in `vinsertps`, bit 0 for `vpermilpd`, and an upper half that stays.

## Loops compiled by LLVM

12 Rust loops whose code contains `vpsllw`, `vpsraw`, `vpsrld`, `vpsrad`, `vpsllq`, `vpsrlw`, `vgf2p8mulb`, `vpsllvd`, `vpsravd`, `vpblendvb`, and two that shuffle floats. The test checks that the instruction is really in the block.

A wider set of 27 loops was planned with the old and the new version, from the same survey:

| | Old | New |
|---|---|---|
| Planned with all proofs | 8 | 21 |
| Refused: "vector shift by a register" | 10 | 0 |
| Refused: "unmodelled instruction VGF2P8MULB" | 3 | 0 |
| Refused for other reasons | 6 | 6 |
| Instructions in the blocks without a formula | 20 | 0 |

These are loops that I wrote to contain such instructions, so the ratio says nothing about real crates. The 6 that are left: 3 with a narrowed load, 2 with `x * 2.0` (both under limits), 1 not cheaper than before.

In 57 calls of `swizzle` both versions return NaN with different bits. LLVM leaves those open, and the existing tests allow it too.

## For Track 2 (`vpblendvb`, masked if-conversion)

- **Nothing is missing in `machine.py` for it.** `VPBLENDVB`, `VBLENDVPS/PD`, `VPCMPEQ/GT*`, `VPMIN/MAX*` and `VPMOVMSKB` work, for xmm and ymm, register and memory. `vpblendvb` takes the second source where bit 7 of the mask byte is set.
- **No file is touched by both tracks.** After the merge `proofs.HERE` changes with `machine.py`, so cached block proofs are made again once.
- **A new mnemonic in the test loops needs a line in `meaning.formal()`,** or the `Meaning` test stops with "no line for". All mnemonics of this report have one.
- **A masked store works only if the whole operand may be read and written.** For an if without an else, load, `vpblendvb` and store asks for the same and is simpler.

## Limits

- **Masked moves ask for more than the processor does.** The whole operand counts as read, and for a store as written. A loop that relies on masked-out elements lying in a forbidden page is refused. That costs loops, not soundness.
- **`VFNMADD`:** the formula negates the first factor. If a contract negates the other one, the proof refuses it, although both mean the same.
- **The plugin and narrowed loads:** in `x << (y & 31)` LLVM loads one byte of `y`, so the plugin promises only that byte, but the vector code reads all four. The planner refuses, which is right. `y.min(31)` works. A fix belongs in the plugin, which Track 2 owns.
- **`x * 2.0`:** LLVM makes `x + x` of it. Float operations are functions without a meaning for the proofs, so the two are not known to be equal and the loop is refused. This was so before. It looks cheap to fix, but needs a rule on the contract's side too.
- **Still without a formula:** `VGF2P8AFFINEINVQB`, `VPHADDW/D`, `VTESTPS/PD`, `VCVTTPS2DQ`, `VCVTPS2DQ`, `VCVTTPD2DQ`, `VUCOMISS`, `VROUNDPS`, `VPDPBUSD`, `VMOVNTDQ`, `VLDDQU`. Blocks with them are refused as before.
- **Speed was not measured.** This track adds meanings, not kernels.

## How to run

```
pare_slot.py -- python3 -B tools/test_pare_opt_x86_ext_isa.py [Processor|Model|Solvers|Blocks]
pare_slot.py -- python3 -B tools/test_pare_opt_x86_ext.py
```

The new file takes about 8 minutes of one core. I ran the classes and groups as separate jobs, each behind the gate with one worker. A round means that every test ran once. During round 1 I still changed two loops of the block test, which has run twice since; nothing else changed.

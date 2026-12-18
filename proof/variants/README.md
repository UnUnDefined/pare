# Four generated Rattle assembly variants

The generator edits private copies of the pinned upstream instruction list and proof. It keeps the `IsScaledSum` specification, the arguments and [bridge theorem](../Bridge.antt) fixed. Each kernel computes the same wrapping multiply-add for equal-length slices.

| Version | Function | Main loop | Cleanup |
| --- | --- | --- | --- |
| 1 | `simd_bridge_variant_v1` | 2 AVX2 vectors, 16 words | Groups of 8 and scalar |
| 2 | `simd_bridge_variant_v2` | 4 AVX2 vectors, 32 words | Groups of 8 and scalar |
| 3 | `simd_bridge_variant_v3` | One word, no AVX2 setup | None |
| 4 | `simd_bridge_variant_v4` | Up to 7 scalar words to reach a 32-byte destination boundary, then 4 AVX2 vectors | Groups of 8 and scalar |

For the wide loops, [generate.py](generate.py) schedules all multiplies and adds before any store. The generated proof checks each access against its input or output slice. Each store extends the proven output prefix by eight words. When the next batch would exceed the slice length, the proof transfers the invariant to the original eight-word loop. Version 3 uses just the original scalar remainder loop and starts at index zero.

## Reproduce

From the project root, set `upstream` to the pinned checkout with both checkers built as described in the [main guide](../../README.md). For example, with a final executable in `$elf` that references version 1, run

```sh
mkdir -p target/variant
python3 proof/variants/check.py "$upstream" --version 1 --emit > target/variant/export.s
cmp kernels/variant.s target/variant/export.s
python3 proof/variants/check.py "$upstream" --version 1 --elf "$elf" 2>target/variant/proof.log
```

Use `kernels/variant2.s`, `kernels/variant3.s` and `kernels/variant4.s` for versions 2, 3 and 4. A linker may remove unused functions. Check each one in the actual executable where it is called.

The export step evaluates the model encoder and checks the reviewed digest. Only the `--elf` step invokes both proof checkers on the extracted bytes. An absent symbol, altered encoding or failed proof causes a nonzero exit. As for the upstream kernel, caller, loader and hardware assumptions remain outside the theorem. These checks cover no other candidate implementation.

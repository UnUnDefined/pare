# Wave 3 verified kernels

[The certificate delta](../certs/wave3_certs_delta.json) adds 12 Linux x86-64 SysV kernels selected from the 25-crate Train findings. On the pinned i9-14900K, the strongest gains were for full byte scans and non-overflowing checked arithmetic. Rust already generated AVX2 lookup tables for population counts and vector FMA for the floating-point maps. Several of those comparisons favored Rust.

## Verification results

Every row passed `antt check src` with `0 rejected, 0 with holes` and `antt-core --kernel both` with `kernel: new`, `kernel: proved`, `axioms: none` and `passed`. All 12 extracted ELF symbols matched the assembled bytes exactly. Each bridge includes those bytes as a literal, the register layout and the functional contract. The delta records the complete bridge statement hashes, symbol hashes, signatures and bytes.

| Certificate | Bytes | Core items | Rejected mutations | Bridge hash prefix |
|---|---:|---:|---:|---|
| `bytes:find_first_delim1` | 269 | 7419 | 8 | `b67bf2e689825375` |
| `bitset:popcnt_u64` | 310 | 7358 | 6 | `475700c6cb3a2b53` |
| `bitset:and_popcnt_u64` | 337 | 7364 | 7 | `899e61946fa73614` |
| `bitset:or_popcnt_u64` | 337 | 7364 | 7 | `eddd3270d0cb5af3` |
| `bitset:xor_popcnt_u64` | 337 | 7364 | 7 | `5198dc462e869258` |
| `bitset:andnot_popcnt_u64` | 339 | 7364 | 7 | `4e90d3e8198203c2` |
| `fp:fma_saxpy_f64` | 202 | 6747 | 5 | `9b45c0a4e7f5e9e2` |
| `fp:fma_affine_f64` | 179 | 6744 | 5 | `3db9f6487783a1a5` |
| `fp:fma_relu_f64` | 207 | 7274 | 6 | `ed488872d7ac504d` |
| `checked:add_i32` | 323 | 7497 | 10 | `0235498a9d615405` |
| `checked:sub_i32` | 322 | 7497 | 10 | `0966fb6b8867d9f6` |
| `checked:add_u32` | 309 | 7497 | 10 | `124f6e85eca95f1e` |

The pinned Rattle revision was `3237c1496bb7566637d2bacf51c67d8c984d4e56`. The checker digests below are SHA-256.

| Binary | Digest |
|---|---|
| `antt` | `8c618d405cd4e29b3361215f5a753d8efbc207cee8b44ddf6f44396640abc692` |
| `antt-core` | `07241d4bc08dd594f9d24d0646826a98d1ddaaa26446ed61cb20d95763942238` |

All **88 controls** failed at their intended declarations. For the 76 instruction edits, replay substituted only the changed code module into the original proof objects and excluded the encoding bridge. This checks the functional proof against the mutation. For each of the 12 ELF controls the harness flipped the last symbol byte in a copy, extracted the symbol again and checked that `Bridge.encoding` failed. No damaged image ran. The front end rejected every case. Core reported `TypeMismatch` on both engines, with a separate `proved` invocation because dual mode stops at the first refusal.

The trusted boundary includes Rattle's machine, encoding and calling-convention models, the enabled native extensions `nat,char,string`, the ELF reader and a compatible execution environment. A caller supplies valid contiguous ranges, non-wrapping addresses, byte lengths below 2⁶³, the modeled SysV stack layout and disjoint writable areas. Read-only inputs may alias each other. Check CPU features before dispatch. The proofs cover the kernel calls. Source-loop recognition, dispatch and the application-level effect of adopting a kernel remain separate integration work.

## Contracts and tests

### Single-byte search

`find_first_delim1(src, len, needle)` returns the least matching offset or `len`. [Bytes.antt](../proof/synthesis/Bytes.antt) and the [scanner generator](../tools/pare_bytes_rattle.py) prove that all earlier offsets miss. Four memory-source VPCMPEQB comparisons cover 128 bytes. The combined mask detects the presence of a match. The hit path examines the original masks in address order before TZCNT. The pinned encoder uses VORPS for bitwise OR. The scanner requires AVX2 and BMI1.

When fewer than 32 bytes remain on entry to cleanup, the scalar loop takes over. Otherwise the scanner compares 32 bytes at a time and can finish with the last in-bounds 32 bytes, overlapping only a prefix already proved clear. This covers a 40-byte miss with loads at offsets 0 and 8. Native tests cover every position through length 512, isolated and competing matches, all needles on a pseudorandom buffer, and 1,026 slices abutting inaccessible pages.

### Bitsets

Each input is an array of `len` 64-bit words. The five functions sum the populations of `a`, `a & b`, `a | b`, `a ^ b` or `a & !b`. [Bitset.antt](../proof/synthesis/Bitset.antt) relates the two VPSHUFB lookups per byte to scalar bit counting. Four vectors contribute at most 32 per byte before VPSADBW widens the sums. The loop processes 16 words at a time and the tail uses POPCNT. Binary operations are fused into the loads and count with no intermediate array. AVX2 and POPCNT are required, plus BMI1 for the ANDN tail.

The result is the sum modulo 2⁶⁴. Each bridge also proves equality to the unbounded mathematical sum for `len < 2^58`, since a word contributes at most 64. Tests compare against Rust `count_ones` for lengths 0 through 257, 1,024 and 65,536, including offset slices, pseudorandom data and extreme bit patterns.

### Binary64 maps

All three AVX2 and FMA3 maps operate on four independent vectors per 16 elements, followed by four-wide cleanup and a scalar tail. The [binary64 specification](../proof/synthesis/Float64.antt) uses Rattle's IEEE-754 `fusing` with one rounding. For SAXPY the addend is the original destination and the vector instruction is VFMADD231PD. Affine and ReLU take a separate bias and use VFMADD132PD. The latter applies MAXPD to the affine result with +0 as its second input, so zeros and unordered comparisons yield +0.

The theorem covers the output bits in each lane under the modeled floating-point environment. NaN propagation quiets the first NaN in source, multiplier, addend order. Invalid operations without a NaN operand use the model's default negative quiet NaN. Use round-to-nearest ties-to-even, gradual underflow and masked exceptions. The proof makes no claim about exception flags or reassociated reductions. Native checks at lengths 0 through 129 compare bit patterns including infinities, signed zeros, subnormals, quiet and signaling NaNs, plus untouched guard words.

### Checked integer arithmetic

For input count `n`, let `stop` be the first index whose mathematical result falls outside the chosen type, or `n` on success. The return value is `stop`. Every output word below it equals the exact result in the type's representation. The word at `stop` and every later in-bounds word retain their initial bits. The caller supplies initialized output storage. The loop can read ahead within valid input ranges and never commits a failing vector.

[Checked.antt](../proof/synthesis/Checked.antt) proves signed overflow against range tests using a 2³¹ bias. The vector expressions are `(a ^ sum) & (b ^ sum)` and `(a ^ b) & (a ^ diff)`. VMOVMSKPS selects only bit 31 of each dword. A raw byte mask would also select bits 7, 15 and 23. Unsigned addition checks `min(a, sum) == a` for success. The main loop combines four masks and commits 32 outputs on success. A failed group retries eight at a time, then one at a time. Tests compare the entire output and index with Rust `checked_add` or `checked_sub` for every stopping position through length 129, random operands and 3,200 boundary pairs and positions per function. These kernels require AVX2.

## Pinned microbenchmarks

The run used WSL2 logical CPU 8 on an Intel Core i9-14900K with `taskset -c 8`. Rust was `1.99.0-nightly (d453bdd8f 2026-08-14)`, LLVM 23.1.0, built with `--edition=2024 -C opt-level=3 -C target-cpu=native`. The [timing harness](../tools/wave3_bench.rs) doubles repetitions until the warmed kernel batch takes at least 0.5 ms. Both sides receive the same warm-up counts. It alternates execution order across 21 pairs with black-boxed inputs and results. Each ELF runs separately. Timed buffers are reused and aligned to 64 bytes on both sides. Allocation, feature checks and proof work are outside timing.

Times are median nanoseconds per call. Speedup is the median of the 21 individual baseline/Pare ratios, so it may differ from dividing the two reported medians. A number below 1 favors the baseline. Near-ties on a virtualized CPU should be interpreted cautiously. These timings measure the selected hot loops and input distributions.

### Scanner misses

The input contains only `A` and the needle is a newline. Each baseline has its own paired Pare measurement. Rust uses `src.iter().position(|&b| b == needle).unwrap_or(src.len())`. The second baseline uses `memchr::memchr` 2.8.4 with the same miss sentinel.

| Bytes | Baseline | Baseline ns | Pare ns | Speedup |
|---:|---|---:|---:|---:|
| 40 | rust | 9.092 | 2.126 | 4.373× |
| 40 | memchr | 2.418 | 2.173 | 1.112× |
| 1,024 | rust | 211.758 | 6.099 | 34.429× |
| 1,024 | memchr | 6.831 | 6.185 | 1.114× |
| 65,536 | rust | 13217.437 | 508.188 | 26.535× |
| 65,536 | memchr | 482.375 | 490.578 | 0.978× |
| 4,194,304 | rust | 824577.000 | 56672.625 | 14.545× |
| 4,194,304 | memchr | 53430.438 | 53199.875 | 0.995× |

### Numeric kernels

Lengths are element counts. The bitset baseline uses Rust iterators and `count_ones`. The FMA baseline uses explicit `mul_add`. Checked inputs never overflow in the timed runs. The native signed loops unrolled four ways with JO and the unsigned loop unrolled eight ways with JB. The observed checked speedups ranged from 2.455× to 3.020×.

| Kernel | Length | Rust ns | Pare ns | Speedup |
|---|---:|---:|---:|---:|
| `popcnt_u64` | 1,024 | 118.600 | 122.301 | 0.967× |
| `popcnt_u64` | 65,536 | 7733.805 | 7810.594 | 0.992× |
| `and_popcnt_u64` | 1,024 | 138.143 | 140.271 | 0.980× |
| `and_popcnt_u64` | 65,536 | 9411.469 | 9367.469 | 0.993× |
| `or_popcnt_u64` | 1,024 | 138.926 | 141.886 | 0.976× |
| `or_popcnt_u64` | 65,536 | 9063.594 | 9127.406 | 0.988× |
| `xor_popcnt_u64` | 1,024 | 139.244 | 141.405 | 0.991× |
| `xor_popcnt_u64` | 65,536 | 9200.172 | 9300.547 | 1.001× |
| `andnot_popcnt_u64` | 1,024 | 139.100 | 140.618 | 0.990× |
| `andnot_popcnt_u64` | 65,536 | 8937.344 | 8980.094 | 0.986× |
| `fma_saxpy_f64` | 1,024 | 49.269 | 52.879 | 0.949× |
| `fma_saxpy_f64` | 65,536 | 8124.812 | 7616.312 | 1.039× |
| `fma_affine_f64` | 1,024 | 39.768 | 44.301 | 0.889× |
| `fma_affine_f64` | 65,536 | 8649.422 | 8002.250 | 1.082× |
| `fma_relu_f64` | 1,024 | 53.525 | 54.680 | 0.962× |
| `fma_relu_f64` | 65,536 | 8246.266 | 8011.719 | 1.032× |
| `add_i32` | 1,024 | 166.190 | 58.425 | 2.850× |
| `add_i32` | 65,536 | 14414.148 | 4759.078 | 3.020× |
| `sub_i32` | 1,024 | 164.489 | 59.622 | 2.762× |
| `sub_i32` | 65,536 | 14439.930 | 4876.938 | 2.948× |
| `add_u32` | 1,024 | 143.969 | 50.818 | 2.840× |
| `add_u32` | 65,536 | 11926.633 | 4865.016 | 2.455× |

### Population-count selection

The certified AVX2 lookup table won at both sizes against [four-way hardware POPCNT](../tools/wave3_popcnt.rs). The separate native Rust comparison above is closer because LLVM generated its own VPSHUFB population count. At 1,024 words each source occupies 8 KiB, matching a Roaring bitset container.

| Words | POPCNT ns | Pare ns | Speedup |
|---:|---:|---:|---:|
| 1,024 | 200.609 | 124.235 | 1.620× |
| 65,536 | 13068.953 | 7947.734 | 1.652× |

## Reproduction

Run from the worktree in `ml-workstation` with the clean pinned checkout and release binaries under `~/rattle-lab/rattle` and the local Cargo source for `memchr-2.8.4`. Use a fresh output parent. The driver creates one project per symbol. Each directory retains the generated AnTT sources, proof cache, positive and negative transcripts, Rust harness, ELF, disassembly, `verification.json` and paired samples in `bench.log`.

```bash
export PATH="/home/micah/envs/simd-bridge/bin:$HOME/.cargo/bin:/usr/local/bin:/usr/bin:/bin"
export RUSTUP_TOOLCHAIN=nightly-2026-08-15
out=$(mktemp -d)
python -B tools/pare_wave3_rattle.py verify --out "$out"
python -B tools/pare_wave3_rattle.py bench --out "$out" --cpu 8
python -B tools/pare_wave3_rattle.py export --out "$out"
PYTHONPATH=tools python -B -m unittest test_pare_wave3_rattle test_merge_ood_certs test_pare_bytes_rattle
```

Export checks the generated modules and logs, reassembles the code, re-extracts the symbols and tests [merge_ood_certs.py](../tools/merge_ood_certs.py) in a temporary directory before writing the delta. This run merged 51 existing keys with 12 new keys for 63 total. Both tracked base manifests stayed unchanged.

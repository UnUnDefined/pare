# Pare on Karpathy’s pretrained stories15M

**Unpadded rows.** Native Rust → Pare in tokens per second. Q8 992.656 → 866.159 tok/s (-12.74%). Q7 935.752 → 889.333 tok/s (-4.96%). Q16 450.723 → 349.599 tok/s (-22.44%).

**Zero-padded rows.** Q8 904.002 → 1311.826 tok/s (+45.11%). Q7 710.710 → 1142.162 tok/s (+60.71%). The changes in layout preserve every logit. Compare like layouts to isolate the compiler effect.

Every native/Pare pair produced byte-identical text, all 256 identical generated IDs and 8,192,000 bit-identical, finite FP32 logits. Quantizing the original FP32 checkpoint is lossy. The unsigned shift and row-sum correction are exact for the quantized values.

Against the faster of the two native layouts for each precision, padded Pare Q8 was +32.15% and padded Pare Q7 was +22.06%. Both comparisons include the per-row checks. These differences combine the compiler and layout effects.

## End-to-end decode

Median elapsed time of 5 serial trials per entry, divided by 256 new tokens. Throughput is the reciprocal of that latency. The final column counts same-round wins. Group order was shuffled deterministically and the order within groups reversed on alternate rounds. Each process loaded and packed weights before timing. Validation and profiling used separate passes.

| Same engine and layout | Native tok/s | ms/token | Pare tok/s | ms/token | Pare / native | Δ throughput | Pare faster, paired trials |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP32 (Pare FMA only) | 140.229 | 7.131180 | 140.467 | 7.119108 | 1.0017× | +0.17% | 3/5 |
| Q8 GS 32 | 563.682 | 1.774051 | 101.676 | 9.835160 | 0.1804× | -81.96% | 0/5 |
| Q8 GS 64 + tail | 795.486 | 1.257093 | 608.504 | 1.643375 | 0.7649× | -23.51% | 0/5 |
| Q8 per row | 992.656 | 1.007398 | 866.159 | 1.154523 | 0.8726× | -12.74% | 0/5 |
| Q7 per row | 935.752 | 1.068659 | 889.333 | 1.124438 | 0.9504× | -4.96% | 1/5 |
| Q16 per row | 450.723 | 2.218656 | 349.599 | 2.860416 | 0.7756× | -22.44% | 0/5 |

| GCC reference | Timed positions | tok/s | ms/position |
|---|---:|---:|---:|
| C FP32 matched | 256 | 168.386 | 5.938720 |
| C Q8 GS 32 matched | 256 | 528.274 | 1.892957 |
| C run.c untouched | 221 | 169.090 | 5.914027 |
| C runq.c untouched | 225 | 518.433 | 1.928889 |

The matched C drivers retain upstream forward computation with rolling cache indexing and a fixed 256-prediction driver. The pristine programs use their own integer-millisecond metric and `-t 0 -n 256 -i "Once upon a time,"`. Their numerator is `pos - 1`, including remaining forced prompt steps and the terminating BOS prediction. They print and flush tokens during timing. Both CLI outputs matched the corresponding driver prefix. Only the matched rows use the Rust timing boundary.

Matched C and Rust FP32 match for all 256 predictions. Matched C and Rust Q8 GS 32 first differ at prediction 57 (ID 4446 vs 1497). Rust checked the v2 RMSNorm parameters and every signed weight byte and FP32 scale against the export built with upstream `quantize()`. Different floating-point paths can change later greedy choices.

A separate untimed check of both C engines disabled implicit contraction with `-ffp-contract=off` and used explicit `fmaf` for the attention value sum. The timed C programs retain the default GCC behavior.

- run.c matched all 8,192,000 Rust logits, all 256 predicted IDs and the rendered text.
- runq.c matched all 8,192,000 Rust logits, all 256 predicted IDs and the rendered text.

## Layout and guard experiments

| Same engine and layout | Native tok/s | ms/token | Pare tok/s | ms/token | Pare / native | Δ throughput | Pare faster, paired trials |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q8 padded to 320 | 904.002 | 1.106192 | 1311.826 | 0.762296 | 1.4511× | +45.11% | 5/5 |
| Q7 padded to 384 | 710.710 | 1.407043 | 1142.162 | 0.875532 | 1.6071× | +60.71% | 5/5 |

The ordinary row width is 288 for 48,128 of 49,856 dot products per token. The remaining 1,728 rows are 768 wide. Each short row leaves 32 elements in Pare’s scalar tail. Zero weight columns and zero activation bytes fill the short row to 320 for Q8 or 384 for Q7. Both backends receive the same extra bytes. The 768-wide projections are unchanged. Padding trades more weight traffic for fewer scalar operations.

| Q7 layout | Backend | Checked tok/s | Hoisted tok/s | Hoisted ms/token | Checked − hoisted µs/token | Equivalent ns/row |
|---|---|---:|---:|---:|---:|---:|
| Q7 per row | native | 935.752 | 990.785 | 1.009300 | +59.358 | +1.191 |
| Q7 per row | pare | 889.333 | 914.968 | 1.092935 | +31.504 | +0.632 |
| Q7 padded to 384 | native | 710.710 | 729.365 | 1.371056 | +35.987 | +0.722 |
| Q7 padded to 384 | pare | 1142.162 | 1227.923 | 0.814384 | +61.149 | +1.227 |

The checked wrappers call `assert!(a.is_ascii())` for each row. The diagnostic copies move it into a checked immutable slice type constructed once per matrix (43 checks per token). This changes wrapper code outside the original lock. Pare leaf hashes still match. Differences of medians include layout, code generation and scheduling noise. Treat them as end-to-end estimates of the guard cost.

## Profile by stage

Percent of a separate instrumented 256-token run. Matmul combines layer projections and the final 32,000-way classifier. The classifier column is a subset of matmul. QK measures scores and AV measures the weighted value sum. Softmax and SwiGLU include their own exponentials. The experiment does not isolate libm time. Quant covers activation preparation, including dispatch and timer overhead even for FP32. Other includes residuals and bookkeeping. Stage clocks perturb small buckets.

| Regime / backend | Matmul | of which classifier | QK | AV | Softmax | RMSNorm | Quant | SwiGLU | RoPE | Argmax | Other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fp32/native | 97.04% | 59.97% | 1.34% | 0.96% | 0.18% | 0.05% | 0.01% | 0.14% | 0.03% | 0.21% | 0.04% |
| fp32/pare | 97.04% | 58.59% | 1.28% | 1.05% | 0.18% | 0.05% | 0.01% | 0.13% | 0.02% | 0.21% | 0.03% |
| q8g32/native | 90.59% | 54.64% | 3.58% | 2.43% | 0.63% | 0.15% | 1.20% | 0.46% | 0.07% | 0.78% | 0.10% |
| q8g32/pare | 97.62% | 59.16% | 0.92% | 0.74% | 0.13% | 0.04% | 0.25% | 0.10% | 0.02% | 0.15% | 0.02% |
| q8g64/native | 88.37% | 53.72% | 4.59% | 3.02% | 0.83% | 0.20% | 1.19% | 0.61% | 0.08% | 1.00% | 0.11% |
| q8g64/pare | 90.06% | 55.86% | 3.79% | 2.98% | 0.69% | 0.16% | 0.88% | 0.48% | 0.07% | 0.79% | 0.09% |
| q8/native | 86.31% | 52.18% | 5.47% | 3.47% | 1.06% | 0.24% | 1.21% | 0.75% | 0.10% | 1.26% | 0.14% |
| q8/pare | 86.99% | 54.22% | 4.94% | 3.64% | 0.99% | 0.20% | 1.08% | 0.77% | 0.09% | 1.18% | 0.13% |
| q7/native | 87.37% | 52.75% | 4.97% | 2.97% | 1.01% | 0.21% | 1.14% | 0.89% | 0.10% | 1.22% | 0.13% |
| q7/pare | 87.30% | 54.54% | 4.69% | 3.43% | 0.96% | 0.20% | 1.06% | 1.00% | 0.09% | 1.15% | 0.13% |
| q7/native-hoist | 86.74% | 51.72% | 5.34% | 3.53% | 1.00% | 0.22% | 1.06% | 0.73% | 0.09% | 1.15% | 0.13% |
| q7/pare-hoist | 85.48% | 53.09% | 5.13% | 4.94% | 1.00% | 0.22% | 1.09% | 0.74% | 0.10% | 1.17% | 0.12% |
| q16/native | 90.54% | 56.00% | 4.84% | 2.42% | 0.45% | 0.12% | 0.53% | 0.38% | 0.07% | 0.55% | 0.09% |
| q16/pare | 92.73% | 57.25% | 3.37% | 2.16% | 0.36% | 0.11% | 0.39% | 0.28% | 0.05% | 0.48% | 0.07% |
| q8pad/native | 87.45% | 53.22% | 5.04% | 3.06% | 1.04% | 0.23% | 1.06% | 0.73% | 0.09% | 1.18% | 0.12% |
| q8pad/pare | 81.38% | 48.11% | 7.18% | 5.50% | 1.31% | 0.35% | 1.44% | 0.94% | 0.12% | 1.62% | 0.15% |
| q7pad/native | 89.09% | 54.38% | 4.40% | 2.94% | 0.78% | 0.18% | 0.92% | 0.59% | 0.07% | 0.90% | 0.11% |
| q7pad/pare | 82.94% | 51.55% | 6.44% | 4.99% | 1.26% | 0.29% | 1.34% | 0.93% | 0.12% | 1.53% | 0.16% |
| q7pad/native-hoist | 89.41% | 55.06% | 4.34% | 2.71% | 0.76% | 0.19% | 0.88% | 0.59% | 0.09% | 0.92% | 0.11% |
| q7pad/pare-hoist | 82.09% | 49.88% | 6.75% | 6.09% | 1.15% | 0.26% | 1.23% | 0.85% | 0.10% | 1.33% | 0.15% |

On padded Pare Q8, the output classifier alone consumed 48.11% of the token time. Attention scores, softmax and value accumulation together consumed 14.00%. A 32-element vector tail in the byte kernels would directly address the slow path for 288-wide rows and small groups without requiring padding. This change remains untested.

### What the CPU executed

On this build, `objdump -d -C -M intel` shows the following behavior. Full dumps are in `/var/tmp/pare-real-llm/{native,pare,native-hoist,pare-hoist}.asm`.

- LLVM’s native byte dots widen bytes with `vpmovzxbd` and `vpmovsxbd`, then issue four YMM `vpdpwssd` instructions per 32 inputs. The Q7 guard includes `vpmovmskb` and high-bit tests. The row matmul calls a dot, subtracts the precomputed correction, converts with `vcvtsi2ss`, then performs two `vmulss` operations and stores one output.
- Pare Q8 uses `vpmovzxbw`, `vpmovsxbw`, `vpmaddwd` and `vpaddd` for 64 inputs per loop. Q7 uses `vpmaddubsw` followed by `vpmaddwd` for 128. The scalar cleanup uses `imul`. At GS 32 the entire Pare dot is scalar, repeated 474,624 times per token. GS 64 needs 261,376 calls and includes a short group in every 288-wide row.
- Native i16 uses XMM `vpmaddwd` in the main loop. Pare uses YMM `vpmaddwd`. Both SAXPY paths use packed FMA. Native FP32 matrix reductions use scalar `vmulss` and `vaddss`.

The system reports 36864K of L3. Streaming the 15,187,968 matrix elements plus per-row metadata touches about 14.86 MiB per token for ordinary byte rows, 16.33 MiB padded Q8, 19.27 MiB padded Q7, 29.16 MiB Q16 and 57.94 MiB FP32, before KV and other traffic. These are logical sizes. The Q16 implementation reads weights twice in quick succession. The tied embedding lookup reads only one dequantized row. With a larger model spilling out of cache, single-stream decode can become DRAM bandwidth bound. A first-order ceiling is sustained bytes/s divided by bytes read per token. For example, 40 GB/s and 1 GB/token imply at most 40 tok/s. Neither DDR5 bandwidth nor cache misses were measured here.

## Model, measurement and verification

- 2026-12-20T14:09:48.112800-06:00 to 2026-12-20T14:11:40.119795-06:00, Linux 6.18.58.1-microsoft-standard-WSL2, Intel(R) Core(TM) i9-14900K, pinned to logical CPU 0. One thread per run, no OpenMP. WSL one-minute load averages at start and end of timing were 1.40 and 1.58. Pinning does not isolate the host, sibling threads or shared cache. The observed spread matters, especially for small differences.
- Branch `pare/ultimate-compiler`, HEAD `4750cf816fae8ba77989052d857d195691ec6506` with the supplied local compiler and certs. rustc 1.99.0-nightly (d453bdd8f 2026-08-14), LLVM version: 23.1.0. `rustc --edition=2021 -C opt-level=3 -C target-cpu=native` for both backends. gcc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0 with `-O3 -march=native` for C.
- Pretrained tied [stories15M](https://huggingface.co/karpathy/tinyllamas/blob/main/stories15M.bin), 60,816,028 bytes, with [llama2.c](https://github.com/karpathy/llama2.c) tokenizer, run.c and runq.c. Six layers, six attention and KV heads of width 48, model width 288, FFN width 768, 32,000 logits. RMSNorm, RoPE, cached causal attention, residuals, SwiGLU and the tied output projection run on every step.
- Greedy temperature zero. The prompt `Once upon a time,` encodes as `[1, 9038, 2501, 263, 931, 29892]`. Five prefill forwards are excluded. Timing covers absolute positions 5 through 260 inclusive, from processing the last prompt ID through the 256th argmax. The last five positions each evict one old KV slot while retaining absolute RoPE. Tokenization, allocation of the main state, loading, weight packing, detokenization and printing are excluded. Activation quantization is included.
- Symmetric Q8 uses round-to-nearest with ties away from zero and absmax/127 for each weight and activation group. `dot(x+128,w) − 128 sum(w)` is the signed dot. GS 32 is directly compatible with upstream v2. GS 64 uses four groups and a 32-wide tail for width 288. Per-row uses one group of 288 or 768. Neither of the latter fits runq.c’s single divisor. The tied embeddings are dequantized from the same codes as the classifier.
- Q7 retains Q8 weights and uses absmax/63 with signed activations −63…63 shifted by 64 into 1…127, correcting by `64 sum(w)`. This keeps pairwise multiply-adds within the signed 16-bit range.
- Q16 uses absmax/32767 for both operands. Splitting each activation into `256 hi + lo` with both parts bounded in magnitude by 128 makes the i32 partial sums exact for chunks of at most 512 entries. The absolute bound is 2,147,418,112. Two i16 dots per chunk are recombined in i64 before rescaling. Tests check extreme values, short tails, unsigned shifts and FMA results.

### What Pare compiled

`pare-fast` lifted four kernels in **262 µs** according to its lock. The measured process wall time was **0.916865 ms**. The internal clock stops after module emission and before lockfile writing. The separate rustc backend and executable builds took 2.775789 s for native and 2.659488 s for Pare. The lock timing covers only the cached kernel lift.

The authored inference code forbids unsafe Rust. The same safe source kernels are the native library and Pare input. Pare generates its own assembly and unsafe ABI wrappers behind a safe interface. All other inference code is built with rustc in both cases. The certification is limited to the four leaves. The lock, generated modules and linked machine bytes were checked against the store. This verifies stored hashes and metadata without rerunning the theorem provers.

`pare-fast: verified ALL 41 dual-AnTT (axioms: none) certs in 0.195 ms (195 us)`

`generated/pare.lock.json` recorded 4 verified hits, 0 misses and the following exact set of promoted kernels.

| Safe input | Canonical IR | Bytes | Axioms |
|---|---|---:|---|
| `llm_dot_u8_i8` | `ai:dot_u8_i8_i32` | 210 | `[]` |
| `llm_dot_u7_i8` | `ai:dot_u7_i8_vpmaddubsw` | 225 | `[]` |
| `llm_dot_i16` | `ai:dot_i16_i32` | 186 | `[]` |
| `llm_fma_saxpy` | `fp:fma_saxpy_f32` | 161 | `[]` |

## Generated English

Each block includes the prompt followed by the full 256 predictions. Greedy generation continues across the model’s BOS story delimiter to keep work fixed. Rendering suppresses this token and does not insert a separator, so the next story can start immediately after a period. The last story may end mid-sentence. The stories are readable but repetitive. Lily’s attempts to reach the sun in Q7 illustrate the limits of this small model. One prompt cannot establish general quality.

### Q8 per row

```text
Once upon a time, there was a little girl named Lily. She loved to play with her toys and her favorite toy was a teddy bear. One day, Lily's mommy told her that they were going to visit her grandma who lived far away. Lily was excited to see her grandma, but she was also a little scared because she had never been to her grandma's house before.
When they arrived, Lily saw that her grandma was very happy to see her. She gave her a big hug and a kiss on the cheek. Lily's mommy told her that they were going to visit her grandma's house. Lily was so excited that she couldn't stop jumping up and down.
When they arrived at her grandma's house, Lily saw that her grandma had a big surprise for her. She had brought a new toy for Lily to play with. Lily was so happy and hugged her grandma tightly. She realized that her grandma was very kind and thoughtful. From that day on, Lily loved visiting her grandma's house and playing with her new toy.Once upon a time, there
```

### Q7 per row

```text
Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine. One day, she saw a big, red ball in the sky. It was the sun! She thought it was so pretty.
Lily wanted to play with the ball, but it was too high up in the sky. She tried to jump and reach it, but she couldn't. Then, she had an idea. She ran inside and got a big box. She put the box on the ground and stood on it. Now she could reach the ball!
Lily was so happy. She played with the ball all day long. She even made a new friend, a little dog named Max. They played together every day and had lots of fun. Lily was glad she could play with her new friend in the sunshine.Once upon a time, there was a little girl named Lily. She loved to play with her toys and her favorite was a teddy bear named Teddy. One day, Lily's mommy told her that they were going to visit her grandma who lived far away. Lily was very excited to see her grandma and hug her tightly.
When they arrived at grandma
```

### Q8 GS 64 + tail

```text
Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine. One day, she saw a big, red ball in the sky. It was the sun! She thought it was so pretty.
Lily wanted to play with the ball, but it was too high up in the sky. She tried to jump and reach it, but she couldn't. Then, she had an idea. She would use a stick to get the ball down.
Lily found a stick and tried to reach the ball. She poked it with the stick, but it didn't work. She was sad. Then, she saw a big, red balloon. She had an idea! She tied the balloon to the ball and it started to float up. Lily was so happy! She played with the balloon all day long.Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine. One day, she saw a big, red ball in the sky. It was the sun! She thought it was so pretty.
Lily wanted to play with the ball, but it was too high up in the sky. She tried to jump
```

### Q8 GS 32

```text
Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine. One day, she saw a big, red ball in the sky. It was the sun! She thought it was so pretty.
Lily's mommy came outside and said, "Lily, it's time to come inside. The sun is going to sleep now." Lily didn't want to go inside yet. She wanted to play with the ball.
But then, Lily's mommy said, "Lily, it's time to come inside now. You can play with the ball tomorrow." Lily was sad, but she knew she had to listen to her mommy. She went inside and took a nap. When she woke up, the sun was still shining. She went outside again and played with the ball some more.Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine. One day, she saw a big, red ball in the sky. It was the sun! She thought it was so pretty.
Lily wanted to play with the ball, but it was too high up in the sky. She tried to
```

### Q16 per row · FP32 · C FP32 matched

```text
Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine. One day, she saw a big, red ball in the sky. It was the sun! She thought it was so pretty.
Lily wanted to play with the ball, but it was too high up in the sky. She tried to jump and reach it, but she couldn't. Then, she had an idea. She would use a stick to knock the ball down.
Lily found a stick and tried to hit the ball. But the stick was too short. She tried again and again, but she couldn't reach it. She felt sad.
Suddenly, a kind man came by and saw Lily. He asked her what was wrong. Lily told him about the ball. The man smiled and said, "I have a useful idea!" He took out a long stick and used it to knock the ball down. Lily was so happy! She thanked the man and they played together in the sunshine.Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine. One day, she saw a big, red ball in the sky.
```

### C Q8 GS 32 matched

```text
Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine. One day, she saw a big, red ball in the sky. It was the sun! She thought it was so pretty.
Lily's mommy came outside and saw her looking up at the sky. "What are you looking at, Lily?" she asked. "The sun is rising!" Lily said. "It's so pretty!"
Lily's mommy smiled and said, "Yes, it is. But it's getting dark outside. We need to go inside now." Lily didn't want to go inside yet. She wanted to play with the ball. "Can we play a little longer, mommy?" she asked. "No, sweetie. It's time for bed," her mommy replied.
Lily was sad, but she knew she had to go inside. She said goodbye to the ball and went inside. She fell asleep dreaming of the pretty sun and the big, red ball.Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine. One day, she saw a big, red ball
```

## Raw evidence

All trial times in nanoseconds, in round order. The untouched C times are reconstructed from the validated position count and upstream millisecond rate.

| Entry | Min–max tok/s | Elapsed ns by round |
|---|---:|---|
| fp32/native | 129.399–150.011 | 1706537332 · 1745146229 · 1978383569 · 1865245163 · 1825582018 |
| fp32/pare | 133.707–149.977 | 1792619554 · 1706932370 · 1907112160 · 1822491532 · 1914640362 |
| q8g32/native | 556.473–584.939 | 456216149 · 437652205 · 451271104 · 460040679 · 454157116 |
| q8g32/pare | 96.991–104.921 | 2439937263 · 2517801062 · 2639419547 · 2543314751 · 2474870102 |
| q8g64/native | 763.620–807.760 | 316925742 · 321815803 · 325819076 · 335245408 · 321712439 |
| q8g64/pare | 605.614–615.281 | 422711599 · 422335128 · 417604687 · 420704110 · 416070259 |
| q8/native | 865.990–1045.356 | 244892638 · 251459360 · 291446704 · 295615254 · 257893872 |
| q8/pare | 757.712–941.313 | 281276545 · 271960689 · 337859438 · 297785623 · 295557862 |
| q7/native | 777.836–979.839 | 261267287 · 269715925 · 329118245 · 273576643 · 299214315 |
| q7/pare | 698.623–925.984 | 287856255 · 282239204 · 276462804 · 292955277 · 366435244 |
| q7/native-hoist | 837.838–1019.874 | 258109682 · 258380889 · 251011371 · 259474496 · 305548273 |
| q7/pare-hoist | 897.047–1003.146 | 255197218 · 265835617 · 285380748 · 279791328 · 283470918 |
| q16/native | 384.703–473.491 | 540664527 · 547405377 · 567975896 · 665448266 · 569540179 |
| q16/pare | 329.144–358.506 | 719605612 · 732266558 · 714074166 · 777774173 · 747236849 |
| q8pad/native | 685.073–940.085 | 283185088 · 272315832 · 287157472 · 280204139 · 373682638 |
| q8pad/pare | 873.045–1375.335 | 186136526 · 195147869 · 264796786 · 189376358 · 293226463 |
| q7pad/native | 681.705–793.702 | 322539345 · 341155145 · 360202959 · 375528868 · 366622276 |
| q7pad/pare | 1021.476–1275.722 | 200670699 · 210878482 · 250617796 · 224136303 · 238688016 |
| q7pad/native-hoist | 666.250–777.731 | 329162842 · 357041579 · 384240011 · 350990212 · 334150907 |
| q7pad/pare-hoist | 916.120–1339.909 | 279439298 · 191057708 · 239820223 · 205213408 · 208482193 |
| run | 162.791–169.547 | 1520312241 · 1512047289 · 1509905814 · 1524885964 · 1572567480 |
| runq | 506.705–540.742 | 484597080 · 491794193 · 480709812 · 505225422 · 473423308 |
| run-cli | 154.437–245.283 | 1307000000 · 1290000000 · 1431000000 · 1348000000 · 901000000 |
| runq-cli | 479.744–542.169 | 446000000 · 415000000 · 434000000 · 421000000 · 469000000 |

### Independent script rerun

One subsequent `ROUNDS=1` run reproduced the binary hashes and all 24 outputs. Its raw record is `verification-3p0CYJ/smoke/results.json` under the temporary directory. This round is excluded from the five-trial summary. The unpadded Q7 comparison and the effect of hoisting the ASCII check on Pare change direction here. Both effects are sensitive to run conditions. The padded layouts still win against their matched native versions.

| Layout | Native tok/s | Pare tok/s |
|---|---:|---:|
| q8 | 1068.700 | 1025.861 |
| q8pad | 1032.138 | 1521.398 |
| q7 | 1032.565 | 1043.277 |
| q7pad | 784.866 | 1329.015 |
| q7/hoist | 1071.306 | 997.414 |
| q7pad/hoist | 750.452 | 1055.722 |

SHA-256 covers only the 256 predicted IDs in little-endian u32 format. The BOS column gives the first generated story delimiter, counting from one. The raw JSON contains the full sequences. The Rust logits are little-endian FP32, before argmax.

| Entry | BOS | ID SHA-256 | Logit SHA-256 |
|---|---:|---|---|
| q8/native | 250 | `e932bfc5f1751a829094ced0a9a7b5503544527658c10b64c41ac6110b64a497` | `374c643ceb692da3b01d09c5c734a1b5fd345cfbbe6d2d92c825bd9055a48b63` |
| q7/native | 173 | `8b61e55737aa70aa3b3a7d69e090738ef31904703ffa48ba895356edb105db8f` | `6377c77a67400e07146a55290f35f11fffb7dcbdf95669ac3242a8e4108cd600` |
| q8g64/native | 181 | `80d28b2401afca8a0f4c30c62afa4addc188efeac41d14b3f0fc326dce252333` | `93f186fe98c9a88c342b27dc5222f984c3edd1054a2978fe5a3abdecb2c7a72d` |
| q8g32/native | 182 | `4a9d06613faf5969c7647065791476bf6c5790a86235dd4ddef16880ec041e0a` | `36b91e89230f9ef8c1fc0a2877740c4ee38141f9e70720d97ca9722d992409b8` |
| q16/native | 217 | `8a31451a9d714e0c662031d754623b160be71c138d69d43f3eaeba892a8cc5a3` | `c46b1416ee597b7d8068dc6c8714ba05a9fba37de08b92336fe697684c3bbe67` |
| fp32/native | 217 | `8a31451a9d714e0c662031d754623b160be71c138d69d43f3eaeba892a8cc5a3` | `3b50a0a68169134320099a787c54b7ff765c4ae008665cfe0265517911417545` |
| run | 217 | `8a31451a9d714e0c662031d754623b160be71c138d69d43f3eaeba892a8cc5a3` | `—` |
| runq | 221 | `0ae725d7aa41cefe0cbd373aa9539bf2392f4533d1a2fdd19d2c68531c9b888a` | `—` |

### Reproduction

From the repository root in WSL `ml-workstation`, run the following command. Allow about 1 GiB of temporary space. Run one instance at a time. The script uses the supplied release binary, nightly-2026-08-15, GNU binutils, GCC, Python 3, taskset and curl.

```sh
BENCH_CPU=0 ROUNDS=5 benchmarks/real_llm_stories15m/run.sh
```

The run writes `results.json`, `build.json`, logit traces, disassembly, the Pare lock, C sources, weights, binaries and `llm_report.md` under `/var/tmp/pare-real-llm/`. Use `SAVE_INITIAL=1` only to refresh the repository copy. Source and binary fingerprints follow.

```text
9d452566490271b920fdb037923aa63b8f1147f7329d6bd8725f06a0d687f3d5  kernels.rs
ea6de47e6b757f1ea3eb1b7a598db7229948fbd480e12058f628abaa9ca092fe  target/release/pare-fast
327bf147b94c8651557f2a5abc32e53e5766a22821ac50a3f1ff823b4452d09a  certs/pare_certs.tsv
a9f4c03605715edd3c9799a575825978db246689fca45c5cf3a06c97956b1d2c  certs/pare_certs.json
cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a  stories15M.bin
b69a4e1360e578fe7a46492d0096155d14166dd60cd4b1cca7377a7d41d80b9d  stories15M_q80.bin
50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361  tokenizer.bin
9c4f2d5c6ae01b71726d1cc37530d71e60bff0ec7cc012565f16a43c1ca658bd  run.c
ba9cc681afca79f994f815dfeffc4a61c5b3ca8c5d4d4dcb75c8d375856ba548  runq.c
9f3d5c8b077164eecaf965887bbab726cca04cba4984842e06796270b4112f11  native
52717848b85d0a7c23794c3b6e1afa346116f12294f19b44114827a68869aa7e  pare
ca1b3ba8d124ac4826d27e2a6698bdd0b8bff5a9512e9ebce1638ab6dc77d9b2  native-hoist
b31be828325941b665fa5e7a6b9d2c20b2abb329f1609014ae408379e04e1035  pare-hoist
```

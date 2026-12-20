# Pare on Karpathy’s pretrained stories15M

[Raw timings, token IDs, logit digests and build evidence](sprint2_samples.json)

**Unpadded rows.** Native Rust → Pare in tokens per second. Q8 936.457 → 1386.969 tok/s (+48.11%). Q7 887.813 → 1272.299 tok/s (+43.31%). Q16 429.934 → 375.919 tok/s (-12.56%).

**Zero-padded rows.** Q8 853.326 → 1275.988 tok/s (+49.53%). Q7 697.572 → 1055.425 tok/s (+51.30%). The changes in layout preserve every logit. Compare like layouts to isolate the compiler effect.

Every native/Pare pair produced byte-identical text, all 256 identical generated IDs and 8,192,000 bit-identical, finite FP32 logits. Quantizing the original FP32 checkpoint is lossy. The unsigned shift and row-sum correction are exact for the quantized values.

Against the faster of the two native layouts for each precision, padded Pare Q8 was +36.26% and padded Pare Q7 was +18.88%. Both comparisons include the per-row checks. These differences combine the compiler and layout effects.

## End-to-end decode

Median elapsed time of 5 serial trials per entry, divided by 256 new tokens. Throughput is the reciprocal of that latency. The final column counts same-round wins. Group order was shuffled deterministically and the order within groups reversed on alternate rounds. Each process loaded and packed weights before timing. Validation and profiling used separate passes.

| Same engine and layout | Native tok/s | ms/token | Pare tok/s | ms/token | Pare / native | Δ throughput | Pare faster, paired trials |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP32 (Pare FMA only) | 145.165 | 6.888716 | 145.372 | 6.878907 | 1.0014× | +0.14% | 2/5 |
| Q8 GS 32 | 570.600 | 1.752542 | 557.393 | 1.794067 | 0.9769× | -2.31% | 2/5 |
| Q8 GS 64 + tail | 786.265 | 1.271836 | 863.135 | 1.158567 | 1.0978× | +9.78% | 4/5 |
| Q8 per row | 936.457 | 1.067855 | 1386.969 | 0.720997 | 1.4811× | +48.11% | 5/5 |
| Q7 per row | 887.813 | 1.126364 | 1272.299 | 0.785979 | 1.4331× | +43.31% | 5/5 |
| Q16 per row | 429.934 | 2.325937 | 375.919 | 2.660150 | 0.8744× | -12.56% | 0/5 |

| GCC reference | Timed positions | tok/s | ms/position |
|---|---:|---:|---:|
| C FP32 matched | 256 | 165.466 | 6.043549 |
| C Q8 GS 32 matched | 256 | 537.666 | 1.859892 |
| C run.c untouched | 221 | 166.541 | 6.004525 |
| C runq.c untouched | 225 | 542.169 | 1.844444 |

The matched C drivers retain upstream forward computation with rolling cache indexing and a fixed 256-prediction driver. The pristine programs use their own integer-millisecond metric and `-t 0 -n 256 -i "Once upon a time,"`. Their numerator is `pos - 1`, including remaining forced prompt steps and the terminating BOS prediction. They print and flush tokens during timing. Both CLI outputs matched the corresponding driver prefix. Only the matched rows use the Rust timing boundary.

Matched C and Rust FP32 match for all 256 predictions. Matched C and Rust Q8 GS 32 first differ at prediction 57 (ID 4446 vs 1497). Rust checked the v2 RMSNorm parameters and every signed weight byte and FP32 scale against the export built with upstream `quantize()`. Different floating-point paths can change later greedy choices.

A separate untimed check of both C engines disabled implicit contraction with `-ffp-contract=off` and used explicit `fmaf` for the attention value sum. The timed C programs retain the default GCC behavior.

- run.c matched all 8,192,000 Rust logits, all 256 predicted IDs and the rendered text.
- runq.c matched all 8,192,000 Rust logits, all 256 predicted IDs and the rendered text.

## Layout and guard experiments

| Same engine and layout | Native tok/s | ms/token | Pare tok/s | ms/token | Pare / native | Δ throughput | Pare faster, paired trials |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q8 padded to 320 | 853.326 | 1.171885 | 1275.988 | 0.783706 | 1.4953× | +49.53% | 5/5 |
| Q7 padded to 384 | 697.572 | 1.433543 | 1055.425 | 0.947486 | 1.5130× | +51.30% | 5/5 |

The ordinary row width is 288 for 48,128 of 49,856 dot products per token. The remaining 1,728 rows are 768 wide. Each short row ends with a certified 32-element AVX2 step. Zero weight columns and zero activation bytes fill the short row to 320 for Q8 or 384 for Q7. Both backends receive the same extra bytes. The 768-wide projections are unchanged. Padding increases weight traffic and replaces the vector tail with full blocks.

| Q7 layout | Backend | Checked tok/s | Hoisted tok/s | Hoisted ms/token | Checked − hoisted µs/token | Equivalent ns/row |
|---|---|---:|---:|---:|---:|---:|
| Q7 per row | native | 887.813 | 948.229 | 1.054598 | +71.766 | +1.439 |
| Q7 per row | pare | 1272.299 | 1909.616 | 0.523666 | +262.313 | +5.261 |
| Q7 padded to 384 | native | 697.572 | 702.298 | 1.423898 | +9.645 | +0.193 |
| Q7 padded to 384 | pare | 1055.425 | 1240.923 | 0.805852 | +141.634 | +2.841 |

The checked wrappers call `assert!(a.is_ascii())` for each row. The diagnostic copies move it into a checked immutable slice type constructed once per matrix (43 checks per token). This changes wrapper code outside the original lock. Pare leaf hashes still match. Differences of medians include layout, code generation and scheduling noise. Treat them as end-to-end estimates of the guard cost.

## Profile by stage

Percent of a separate instrumented 256-token run. Matmul combines layer projections and the final 32,000-way classifier. The classifier column is a subset of matmul. QK measures scores and AV measures the weighted value sum. Softmax and SwiGLU include their own exponentials. The experiment does not isolate libm time. Quant covers activation preparation, including dispatch and timer overhead even for FP32. Other includes residuals and bookkeeping. Stage clocks perturb small buckets.

| Regime / backend | Matmul | of which classifier | QK | AV | Softmax | RMSNorm | Quant | SwiGLU | RoPE | Argmax | Other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fp32/native | 97.26% | 60.82% | 1.22% | 0.87% | 0.18% | 0.05% | 0.01% | 0.14% | 0.02% | 0.22% | 0.03% |
| fp32/pare | 96.90% | 57.91% | 1.28% | 1.17% | 0.19% | 0.05% | 0.01% | 0.13% | 0.02% | 0.21% | 0.03% |
| q8g32/native | 90.82% | 54.67% | 3.48% | 2.42% | 0.62% | 0.15% | 1.14% | 0.49% | 0.07% | 0.72% | 0.09% |
| q8g32/pare | 90.27% | 54.90% | 3.27% | 3.13% | 0.65% | 0.15% | 1.16% | 0.47% | 0.06% | 0.74% | 0.09% |
| q8g64/native | 87.83% | 52.68% | 4.59% | 3.33% | 0.92% | 0.20% | 1.18% | 0.68% | 0.08% | 1.07% | 0.12% |
| q8g64/pare | 85.61% | 52.14% | 4.95% | 4.63% | 1.02% | 0.22% | 1.37% | 0.76% | 0.09% | 1.22% | 0.12% |
| q8/native | 86.56% | 52.45% | 5.39% | 3.05% | 1.15% | 0.24% | 1.21% | 0.82% | 0.10% | 1.34% | 0.14% |
| q8/pare | 77.52% | 46.41% | 7.73% | 7.41% | 1.63% | 0.33% | 1.83% | 1.16% | 0.14% | 2.07% | 0.18% |
| q7/native | 86.86% | 52.39% | 5.08% | 3.38% | 1.05% | 0.22% | 1.13% | 0.78% | 0.09% | 1.28% | 0.13% |
| q7/pare | 79.88% | 49.13% | 7.16% | 6.73% | 1.42% | 0.28% | 1.50% | 1.04% | 0.12% | 1.69% | 0.17% |
| q7/native-hoist | 86.50% | 52.35% | 5.38% | 3.17% | 1.15% | 0.23% | 1.19% | 0.84% | 0.10% | 1.31% | 0.13% |
| q7/pare-hoist | 74.40% | 44.04% | 9.38% | 7.18% | 1.99% | 0.39% | 2.13% | 1.48% | 0.17% | 2.65% | 0.22% |
| q16/native | 90.73% | 56.36% | 4.53% | 2.41% | 0.51% | 0.14% | 0.56% | 0.38% | 0.06% | 0.61% | 0.08% |
| q16/pare | 91.86% | 56.40% | 3.71% | 2.46% | 0.42% | 0.11% | 0.47% | 0.33% | 0.05% | 0.52% | 0.07% |
| q8pad/native | 87.80% | 53.02% | 4.85% | 2.76% | 1.05% | 0.21% | 1.10% | 0.78% | 0.08% | 1.24% | 0.13% |
| q8pad/pare | 79.73% | 48.71% | 6.96% | 6.85% | 1.45% | 0.30% | 1.54% | 1.06% | 0.12% | 1.82% | 0.17% |
| q7pad/native | 89.53% | 55.32% | 4.21% | 2.60% | 0.83% | 0.18% | 0.91% | 0.59% | 0.08% | 0.97% | 0.11% |
| q7pad/pare | 81.61% | 51.12% | 6.60% | 6.17% | 1.26% | 0.28% | 1.40% | 0.91% | 0.12% | 1.49% | 0.16% |
| q7pad/native-hoist | 89.44% | 55.07% | 4.33% | 2.57% | 0.80% | 0.18% | 0.97% | 0.59% | 0.08% | 0.94% | 0.11% |
| q7pad/pare-hoist | 81.86% | 50.90% | 6.90% | 5.13% | 1.33% | 0.29% | 1.45% | 0.98% | 0.12% | 1.77% | 0.16% |

On padded Pare Q8, the output classifier alone consumed 48.71% of the token time. Attention scores, softmax and value accumulation together consumed 15.26%. The 32-element vector tail handles width 288 and group size 32 without padding.

### What the CPU executed

On this build, `objdump -d -C -M intel` shows the following behavior. Full dumps are in `target/pare-real-llm/{native,pare,native-hoist,pare-hoist}.asm`.

- LLVM’s native byte dots widen bytes with `vpmovzxbd` and `vpmovsxbd`, then issue four YMM `vpdpwssd` instructions per 32 inputs. The Q7 guard includes `vpmovmskb` and high-bit tests. The row matmul calls a dot, subtracts the precomputed correction, converts with `vcvtsi2ss`, then performs two `vmulss` operations and stores one output.
- Pare Q8 uses `vpmovzxbw`, `vpmovsxbw`, `vpmaddwd` and `vpaddd` for 64 inputs per loop. Q7 uses `vpmaddubsw` followed by `vpmaddwd` for 128. Remainders under 32 use scalar `imul`. At GS 32 each of the 474,624 dots uses the vector tail. GS 64 needs 261,376 calls and includes a short group in every 288-wide row.
- Native i16 uses XMM `vpmaddwd` in the main loop. Pare uses YMM `vpmaddwd`. Both SAXPY paths use packed FMA. Native FP32 matrix reductions use scalar `vmulss` and `vaddss`.

The system reports 36864K of L3. Streaming the 15,187,968 matrix elements plus per-row metadata touches about 14.86 MiB per token for ordinary byte rows, 16.33 MiB padded Q8, 19.27 MiB padded Q7, 29.16 MiB Q16 and 57.94 MiB FP32, before KV and other traffic. These are logical sizes. The Q16 implementation reads weights twice in quick succession. The tied embedding lookup reads only one dequantized row. With a larger model spilling out of cache, single-stream decode can become DRAM bandwidth bound. A first-order ceiling is sustained bytes/s divided by bytes read per token. For example, 40 GB/s and 1 GB/token imply at most 40 tok/s. Neither DDR5 bandwidth nor cache misses were measured here.

## Model, measurement and verification

- 2026-12-20T16:44:21.001022-06:00 to 2026-12-20T16:45:56.842520-06:00, Linux 6.18.58.1-microsoft-standard-WSL2, Intel(R) Core(TM) i9-14900K, pinned to logical CPU 0. One thread per run, no OpenMP. WSL one-minute load averages at start and end of timing were 0.76 and 1.00. Pinning does not isolate the host, sibling threads or shared cache. The observed spread matters, especially for small differences.
- Branch `feat/ood-unified`, HEAD `a2890940dfd9ddc24460d11987225169c808af66` with the supplied local compiler and certs. rustc 1.99.0-nightly (d453bdd8f 2026-08-14), LLVM version: 23.1.0. `rustc --edition=2021 -C opt-level=3 -C target-cpu=native` for both backends. gcc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0 with `-O3 -march=native` for C.
- Pretrained tied [stories15M](https://huggingface.co/karpathy/tinyllamas/blob/main/stories15M.bin), 60,816,028 bytes, with [llama2.c](https://github.com/karpathy/llama2.c) tokenizer, run.c and runq.c. Six layers, six attention and KV heads of width 48, model width 288, FFN width 768, 32,000 logits. RMSNorm, RoPE, cached causal attention, residuals, SwiGLU and the tied output projection run on every step.
- Greedy temperature zero. The prompt `Once upon a time,` encodes as `[1, 9038, 2501, 263, 931, 29892]`. Five prefill forwards are excluded. Timing covers absolute positions 5 through 260 inclusive, from processing the last prompt ID through the 256th argmax. The last five positions each evict one old KV slot while retaining absolute RoPE. Tokenization, allocation of the main state, loading, weight packing, detokenization and printing are excluded. Activation quantization is included.
- Symmetric Q8 uses round-to-nearest with ties away from zero and absmax/127 for each weight and activation group. `dot(x+128,w) − 128 sum(w)` is the signed dot. GS 32 is directly compatible with upstream v2. GS 64 uses four groups and a 32-wide tail for width 288. Per-row uses one group of 288 or 768. Neither of the latter fits runq.c’s single divisor. The tied embeddings are dequantized from the same codes as the classifier.
- Q7 retains Q8 weights and uses absmax/63 with signed activations −63…63 shifted by 64 into 1…127, correcting by `64 sum(w)`. This keeps pairwise multiply-adds within the signed 16-bit range.
- Q16 uses absmax/32767 for both operands. Splitting each activation into `256 hi + lo` with both parts bounded in magnitude by 128 makes the i32 partial sums exact for chunks of at most 512 entries. The absolute bound is 2,147,418,112. Two i16 dots per chunk are recombined in i64 before rescaling. Tests check extreme values, short tails, unsigned shifts and FMA results.

### What Pare compiled

`pare-fast` lifted four kernels in **297 µs** according to its lock. The measured process wall time was **0.863120 ms**. The internal clock stops after module emission and before lockfile writing. The separate rustc backend and executable builds took 2.769564 s for native and 2.741849 s for Pare. The lock timing covers only the cached kernel lift.

The authored inference code forbids unsafe Rust. The same safe source kernels are the native library and Pare input. Pare generates its own assembly and unsafe ABI wrappers behind a safe interface. All other inference code is built with rustc in both cases. The certification is limited to the four leaves. The lock, generated modules and linked machine bytes were checked against the store. This verifies stored hashes and metadata without rerunning the theorem provers.

`pare-fast: verified ALL 51 dual-AnTT (axioms: none) certs in 0.198 ms (198 us)`

`generated/pare.lock.json` recorded 4 verified hits, 0 misses and the following exact set of promoted kernels.

| Safe input | Canonical IR | Bytes | Axioms |
|---|---|---:|---|
| `llm_dot_u8_i8` | `ai:dot_u8_i8_i32` | 273 | `[]` |
| `llm_dot_u7_i8` | `ai:dot_u7_i8_vpmaddubsw` | 265 | `[]` |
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
| fp32/native | 139.088–147.027 | 1741172873 · 1790975412 · 1763511235 · 1840565766 · 1748501570 |
| fp32/pare | 137.804–145.513 | 1760563061 · 1759287121 · 1857712482 · 1820712530 · 1761000266 |
| q8g32/native | 521.146–573.419 | 468651834 · 491225289 · 446444752 · 448650677 · 446940035 |
| q8g32/pare | 546.946–572.306 | 459281077 · 450788984 · 461748462 · 468053344 · 447313541 |
| q8g64/native | 742.784–829.002 | 331637093 · 344649098 · 325590114 · 314339865 · 308805066 |
| q8g64/pare | 702.161–907.771 | 296593228 · 364588838 · 298530068 · 292614794 · 282009428 |
| q8/native | 901.755–989.227 | 263611627 · 283890932 · 283786084 · 273370781 · 258787896 |
| q8/pare | 1299.440–1500.057 | 171754553 · 184575208 · 187774311 · 197007999 · 170660130 |
| q7/native | 806.408–940.296 | 273052501 · 272254585 · 298900513 · 288349109 · 317457167 |
| q7/pare | 1110.109–1366.793 | 195336745 · 203062853 · 230607950 · 187299801 · 201210566 |
| q7/native-hoist | 903.915–1057.512 | 242077721 · 269976973 · 267551809 · 276992637 · 283212499 |
| q7/pare-hoist | 1740.218–2006.878 | 127561302 · 138323342 · 131063368 · 147107976 · 134058369 |
| q16/native | 409.091–483.133 | 545332488 · 621369739 · 595439761 · 625777458 · 529874721 |
| q16/pare | 373.868–418.235 | 612095966 · 684733946 · 680998443 · 682822793 · 651288233 |
| q8pad/native | 789.131–909.520 | 302683708 · 296519918 · 324407562 · 300002509 · 281467255 |
| q8pad/pare | 1025.716–1311.542 | 195190099 · 195346109 · 249581858 · 200628783 · 217525883 |
| q7pad/native | 659.235–755.261 | 372088260 · 338955679 · 366986985 · 388329101 · 358471461 |
| q7pad/pare | 915.798–1158.582 | 220959846 · 279537726 · 242556408 · 261544848 · 232087378 |
| q7pad/native-hoist | 693.536–737.658 | 347044113 · 357185299 · 364517849 · 365365457 · 369122968 |
| q7pad/pare-hoist | 1122.143–1347.436 | 199077218 · 228134857 · 189990417 · 212346627 · 206298029 |
| run | 164.394–166.513 | 1557237133 · 1547148524 · 1537415839 · 1556000269 · 1547135777 |
| runq | 508.680–565.251 | 503263129 · 452895949 · 478828111 · 476132352 · 474888348 |
| run-cli | 30.862–240.217 | 7161000000 · 1348000000 · 1327000000 · 920000000 · 1327000000 |
| runq-cli | -38.078–551.471 | -5909000000 · 427000000 · 408000000 · 426000000 · 415000000 |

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

From the repository root in WSL `ml-workstation`, run the following command. Allow about 1 GiB of temporary space. Run one instance at a time. The script builds the release binary and uses nightly-2026-08-15, GNU binutils, GCC, Python 3, taskset and curl.

```sh
BENCH_CPU=0 ROUNDS=5 benchmarks/real_llm_stories15m/run.sh
```

The run writes `results.json`, `build.json`, logit traces, disassembly, the Pare lock, C sources, weights, binaries and `llm_report.md` under `target/pare-real-llm/`. Use `SAVE_INITIAL=1` only to refresh the repository copy. Source and binary fingerprints follow.

```text
9d452566490271b920fdb037923aa63b8f1147f7329d6bd8725f06a0d687f3d5  kernels.rs
d09c2c1c288b6552a6ece339996fba7ea880b7cab2a4d73296c3d13485edd546  target/release/pare-fast
2205799b5dbee62c1a5b079942e955b77121852c16ca156ed2482b79bbe79705  certs/pare_certs.tsv
1b66973874a97ea24030ee7846b2c60c1a6065b6010c4e38f3caa7328020d355  certs/pare_certs.json
cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a  stories15M.bin
b69a4e1360e578fe7a46492d0096155d14166dd60cd4b1cca7377a7d41d80b9d  stories15M_q80.bin
50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361  tokenizer.bin
9c4f2d5c6ae01b71726d1cc37530d71e60bff0ec7cc012565f16a43c1ca658bd  run.c
ba9cc681afca79f994f815dfeffc4a61c5b3ca8c5d4d4dcb75c8d375856ba548  runq.c
9f3d5c8b077164eecaf965887bbab726cca04cba4984842e06796270b4112f11  native
6f81bc1506872cf0b711dc93e5810bc223c388a1a09fd81507b4a0574cd244fa  pare
6fbd674bf2e399e8cbe2820a8648870a599cf29b98add6994123aa66e6edff5f  native-hoist
39e3154b914d3832ba09ff73a657ee4e233ceb5b5d74fcac9fbd2fd1845ed719  pare-hoist
```

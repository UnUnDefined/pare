"""Render the measured run, keeping raw timings and full decoded stories."""
import json
from statistics import median
from bench import D, C, REGIMES, variants

data = json.loads((D / "results.json").read_text())
build = data["build"]
lock = build["lock"]
r = data["results"]
names = {
    "fp32": "FP32 (Pare FMA only)", "q8g32": "Q8 GS 32", "q8g64": "Q8 GS 64 + tail",
    "q8": "Q8 per row", "q7": "Q7 per row", "q16": "Q16 per row",
    "q8pad": "Q8 padded to 320", "q7pad": "Q7 padded to 384",
    "run": "C FP32 matched", "runq": "C Q8 GS 32 matched",
    "run-cli": "C run.c untouched", "runq-cli": "C runq.c untouched",
}
lines = []


def p(line=""):
    lines.append(line)


def ms(name):
    return median(r[name]["ns"]) / r[name]["tokens"] / 1e6


def rate(name):
    return 1000 / ms(name)


def ratio(mode):
    return rate(mode + "/pare") / rate(mode + "/native")


def compare(mode):
    return f"{rate(mode+'/native'):.3f} → {rate(mode+'/pare'):.3f} tok/s ({ratio(mode)-1:+.2%})"


def table(modes):
    p("| Same engine and layout | Native tok/s | ms/token | Pare tok/s | ms/token | Pare / native | Δ throughput | Pare faster, paired trials |")
    p("|---|---:|---:|---:|---:|---:|---:|---:|")
    for mode in modes:
        a, b = variants(mode)[:2]
        wins = sum(x > y for x, y in zip(r[a]["ns"], r[b]["ns"]))
        p(f"| {names[mode]} | {rate(a):.3f} | {ms(a):.6f} | {rate(b):.3f} | {ms(b):.6f} | "
          f"{ratio(mode):.4f}× | {ratio(mode)-1:+.2%} | {wins}/{data['rounds']} |")
    p()


def first_difference(a, b):
    for i, (x, y) in enumerate(zip(r[a]["ids"][6:], r[b]["ids"][6:]), 1):
        if x != y:
            return f"first differ at prediction {i} (ID {x} vs {y})"
    return "match for all 256 predictions"


p("# Pare on Karpathy’s pretrained stories15M")
p()
p(f"**Unpadded rows.** Native Rust → Pare in tokens per second. Q8 {compare('q8')}. Q7 {compare('q7')}. "
  f"Q16 {compare('q16')}.")
p()
p(f"**Zero-padded rows.** Q8 {compare('q8pad')}. Q7 {compare('q7pad')}. "
  "The changes in layout preserve every logit. Compare like layouts to isolate the compiler effect.")
p()
p("Every native/Pare pair produced byte-identical text, all 256 identical generated IDs and "
  "8,192,000 bit-identical, finite FP32 logits. Quantizing the original FP32 checkpoint is lossy. "
  "The unsigned shift and row-sum correction are exact for the quantized values.")
p()
p(f"Against the faster of the two native layouts for each precision, padded Pare Q8 was "
  f"{rate('q8pad/pare')/max(rate('q8/native'),rate('q8pad/native'))-1:+.2%} and padded Pare Q7 was "
  f"{rate('q7pad/pare')/max(rate('q7/native'),rate('q7pad/native'))-1:+.2%}. "
  "Both comparisons include the per-row checks. These differences combine the compiler and layout effects.")
p()
p("## End-to-end decode")
p()
p(f"Median elapsed time of {data['rounds']} serial trials per entry, divided by 256 new tokens. "
  "Throughput is the reciprocal of that latency. The final column counts same-round wins. "
  "Group order was shuffled deterministically and the order within groups reversed on alternate rounds. "
  "Each process loaded and packed weights before timing. Validation and profiling used separate passes.")
p()
table(REGIMES[:6])
p("| GCC reference | Timed positions | tok/s | ms/position |")
p("|---|---:|---:|---:|")
for key in C:
    p(f"| {names[key]} | {r[key]['tokens']} | {rate(key):.3f} | {ms(key):.6f} |")
p()
p("The matched C drivers retain upstream forward computation with rolling cache indexing and a "
  "fixed 256-prediction driver. The pristine programs use their own integer-millisecond metric "
  "and `-t 0 -n 256 -i \"Once upon a time,\"`. Their numerator is `pos - 1`, including remaining "
  "forced prompt steps and the terminating BOS prediction. They print and flush tokens during timing. "
  "Both CLI outputs matched the corresponding driver prefix. Only the matched rows use the Rust timing boundary.")
p()
p(f"Matched C and Rust FP32 {first_difference('run','fp32/native')}. "
  f"Matched C and Rust Q8 GS 32 {first_difference('runq','q8g32/native')}. "
  "Rust checked the v2 RMSNorm parameters and every signed weight byte and FP32 scale against the "
  "export built with upstream `quantize()`. Different floating-point paths can change later greedy choices.")
p()
p("A separate untimed check of both C engines disabled implicit contraction with "
  "`-ffp-contract=off` and used explicit `fmaf` for the attention value sum. "
  "The timed C programs retain the default GCC behavior.")
p()
for key, checks in data["contract"].items():
    if all(checks.values()):
        p(f"- {key}.c matched all 8,192,000 Rust logits, all 256 predicted IDs and the rendered text.")
    else:
        p(f"- {key}.c differed from Rust in " + ", ".join(k for k, v in checks.items() if not v) + ".")
p()
p("## Layout and guard experiments")
p()
table(REGIMES[6:])
p("The ordinary row width is 288 for 48,128 of 49,856 dot products per token. "
  "The remaining 1,728 rows are 768 wide. Each short row leaves 32 elements in Pare’s scalar tail. "
  "Zero weight columns and zero activation bytes fill the short row to 320 for Q8 or 384 for Q7. "
  "Both backends receive the same extra bytes. The 768-wide projections are unchanged. "
  "Padding trades more weight traffic for fewer scalar operations.")
p()
p("| Q7 layout | Backend | Checked tok/s | Hoisted tok/s | Hoisted ms/token | Checked − hoisted µs/token | Equivalent ns/row |")
p("|---|---|---:|---:|---:|---:|---:|")
for mode in ["q7", "q7pad"]:
    for backend in ["native", "pare"]:
        a = mode + "/" + backend
        b = a + "-hoist"
        diff = (ms(a) - ms(b)) * 1000
        p(f"| {names[mode]} | {backend} | {rate(a):.3f} | {rate(b):.3f} | {ms(b):.6f} | "
          f"{diff:+.3f} | {diff*1000/49856:+.3f} |")
p()
p("The checked wrappers call `assert!(a.is_ascii())` for each row. The diagnostic copies move it into a "
  "checked immutable slice type constructed once per matrix (43 checks per token). This changes wrapper "
  "code outside the original lock. Pare leaf hashes still match. Differences of medians include layout, "
  "code generation and scheduling noise. Treat them as end-to-end estimates of the guard cost.")
p()
p("## Profile by stage")
p()
p("Percent of a separate instrumented 256-token run. Matmul combines layer projections and the final "
  "32,000-way classifier. The classifier column is a subset of matmul. QK measures scores and AV measures "
  "the weighted value sum. Softmax and SwiGLU include their own exponentials. The experiment does not "
  "isolate libm time. Quant covers activation preparation, including dispatch and timer overhead even for "
  "FP32. Other includes residuals and bookkeeping. Stage clocks perturb small buckets.")
p()
p("| Regime / backend | Matmul | of which classifier | QK | AV | Softmax | RMSNorm | Quant | SwiGLU | RoPE | Argmax | Other |")
p("|---|" + "---:|"*11)
for mode in REGIMES:
    for key in variants(mode):
        times = r[key]["profile"]
        cols = [times["layers"]+times["classifier"], *list(times.values())[1:]]
        p(f"| {key} | " + " | ".join(f"{v/sum(times.values()):.2%}" for v in cols) + " |")
p()
t = r["q8pad/pare"]["profile"]
p(f"On padded Pare Q8, the output classifier alone consumed {t['classifier']/sum(t.values()):.2%} "
  f"of the token time. Attention scores, softmax and value accumulation together consumed "
  f"{(t['scores']+t['values']+t['softmax'])/sum(t.values()):.2%}. "
  "A 32-element vector tail in the byte kernels would directly address the slow path for "
  "288-wide rows and small groups without requiring padding. This change remains untested.")
p()
p("### What the CPU executed")
p()
p("On this build, `objdump -d -C -M intel` shows the following behavior. Full dumps are in "
  "`/var/tmp/pare-real-llm/{native,pare,native-hoist,pare-hoist}.asm`.")
p()
p("- LLVM’s native byte dots widen bytes with `vpmovzxbd` and `vpmovsxbd`, then issue four YMM "
  "`vpdpwssd` instructions per 32 inputs. The Q7 guard includes `vpmovmskb` and high-bit tests. "
  "The row matmul calls a dot, subtracts the precomputed correction, converts with `vcvtsi2ss`, "
  "then performs two `vmulss` operations and stores one output.")
p("- Pare Q8 uses `vpmovzxbw`, `vpmovsxbw`, `vpmaddwd` and `vpaddd` for 64 inputs per loop. "
  "Q7 uses `vpmaddubsw` followed by `vpmaddwd` for 128. The scalar cleanup uses `imul`. "
  "At GS 32 the entire Pare dot is scalar, repeated 474,624 times per token. GS 64 needs 261,376 calls "
  "and includes a short group in every 288-wide row.")
p("- Native i16 uses XMM `vpmaddwd` in the main loop. Pare uses YMM `vpmaddwd`. "
  "Both SAXPY paths use packed FMA. Native FP32 matrix reductions use scalar `vmulss` and `vaddss`.")
p()
p(f"The system reports {data['l3']} of L3. Streaming the 15,187,968 matrix elements plus per-row metadata "
  "touches about 14.86 MiB per token for ordinary byte rows, 16.33 MiB padded Q8, 19.27 MiB padded Q7, "
  "29.16 MiB Q16 and 57.94 MiB FP32, before KV and other traffic. These are logical sizes. "
  "The Q16 implementation reads weights twice in quick succession. The tied embedding lookup reads only "
  "one dequantized row. With a larger model spilling out of cache, single-stream decode can become DRAM "
  "bandwidth bound. A first-order ceiling is sustained bytes/s divided by bytes read per token. "
  "For example, 40 GB/s and 1 GB/token imply at most 40 tok/s. Neither DDR5 bandwidth nor cache misses "
  "were measured here.")
p()
p("## Model, measurement and verification")
p()
p(f"- {data['start']} to {data['end']}, {build['uname']}, "
  f"{data['cpu_model']}, pinned to logical CPU {data['cpu']}. One thread per run, no OpenMP. "
  f"WSL one-minute load averages at start and end of timing were {data['load_start'][0]:.2f} "
  f"and {data['load_end'][0]:.2f}. Pinning does not isolate the host, sibling threads or shared cache. "
  "The observed spread matters, especially for small differences.")
p(f"- Branch `{build['branch']}`, HEAD `{build['head']}` with the supplied local compiler and certs. "
  f"{build['rustc'].splitlines()[0]}, {build['rustc'].splitlines()[-1]}. "
  f"`{' '.join(build['flags'])}` for both backends. {build['gcc']} with `-O3 -march=native` for C.")
p("- Pretrained tied [stories15M](https://huggingface.co/karpathy/tinyllamas/blob/main/stories15M.bin), "
  "60,816,028 bytes, with [llama2.c](https://github.com/karpathy/llama2.c) tokenizer, run.c and runq.c. "
  "Six layers, six attention and KV heads of width 48, model width 288, FFN width 768, 32,000 logits. "
  "RMSNorm, RoPE, cached causal attention, residuals, SwiGLU and the tied output projection run on every step.")
p("- Greedy temperature zero. The prompt `Once upon a time,` encodes as `[1, 9038, 2501, 263, 931, 29892]`. "
  "Five prefill forwards are excluded. Timing covers absolute positions 5 through 260 inclusive, "
  "from processing the last prompt ID through the 256th argmax. The last five positions each evict "
  "one old KV slot while retaining absolute RoPE. Tokenization, allocation of the main state, loading, "
  "weight packing, detokenization and printing are excluded. Activation quantization is included.")
p("- Symmetric Q8 uses round-to-nearest with ties away from zero and absmax/127 for each weight and "
  "activation group. `dot(x+128,w) − 128 sum(w)` is the signed dot. GS 32 is directly compatible with "
  "upstream v2. GS 64 uses four groups and a 32-wide tail for width 288. Per-row uses one group of 288 "
  "or 768. Neither of the latter fits runq.c’s single divisor. The tied embeddings are dequantized "
  "from the same codes as the classifier.")
p("- Q7 retains Q8 weights and uses absmax/63 with signed activations −63…63 shifted by 64 into "
  "1…127, correcting by `64 sum(w)`. This keeps pairwise multiply-adds within the signed 16-bit range.")
p("- Q16 uses absmax/32767 for both operands. Splitting each activation into `256 hi + lo` with "
  "both parts bounded in magnitude by 128 makes the i32 partial sums exact for chunks of at most "
  "512 entries. The absolute bound is 2,147,418,112. Two i16 dots per chunk are recombined in i64 "
  "before rescaling. Tests check extreme values, short tails, unsigned shifts and FMA results.")
p()
p("### What Pare compiled")
p()
p(f"`pare-fast` lifted four kernels in **{lock['elapsed_us']} µs** according to its lock. "
  f"The measured process wall time was **{build['pare_wall_ns']/1e6:.6f} ms**. The internal clock stops "
  "after module emission and before lockfile writing. The separate rustc backend and executable builds took "
  f"{sum(build['rustc_ns']['native'])/1e9:.6f} s for native and {sum(build['rustc_ns']['pare'])/1e9:.6f} s "
  "for Pare. The lock timing covers only the cached kernel lift.")
p()
p("The authored inference code forbids unsafe Rust. The same safe source kernels are the native library "
  "and Pare input. Pare generates its own assembly and unsafe ABI wrappers behind a safe interface. "
  "All other inference code is built with rustc in both cases. The certification is limited to the "
  "four leaves. The lock, generated modules and linked machine bytes were checked against the store. "
  "This verifies stored hashes and metadata without rerunning the theorem provers.")
p()
p(f"`{build['verify']}`")
p()
p(f"`generated/pare.lock.json` recorded {lock['verified_hits']} verified hits, "
  f"{lock['cache_misses']} misses and the following exact set of promoted kernels.")
p()
p("| Safe input | Canonical IR | Bytes | Axioms |")
p("|---|---|---:|---|")
for k in lock["kernels"]:
    p(f"| `{k['function']}` | `{k['canonical_ir']}` | {k['bytes']} | `{k['axioms']}` |")
p()
p("## Generated English")
p()
p("Each block includes the prompt followed by the full 256 predictions. Greedy generation continues "
  "across the model’s BOS story delimiter to keep work fixed. Rendering suppresses this token and "
  "does not insert a separator, so the next story can start immediately after a period. The last "
  "story may end mid-sentence. The stories are readable but repetitive. Lily’s attempts to reach "
  "the sun in Q7 illustrate the limits of this small model. One prompt cannot establish general quality.")
p()
seen = set()
outputs = ["q8/native", "q7/native", "q8g64/native", "q8g32/native", "q16/native", "fp32/native", "run", "runq"]
for key in outputs:
    entry = r[key]
    if entry["text"] in seen:
        continue
    seen.add(entry["text"])
    labels = [names[k.split("/")[0]].replace(" (Pare FMA only)", "") for k in outputs if r[k]["text"] == entry["text"]]
    p("### " + " · ".join(labels))
    p()
    p("```text")
    p(entry["text"])
    p("```")
    p()
p("## Raw evidence")
p()
p("All trial times in nanoseconds, in round order. The untouched C times are reconstructed "
  "from the validated position count and upstream millisecond rate.")
p()
p("| Entry | Min–max tok/s | Elapsed ns by round |")
p("|---|---:|---|")
for key, row in r.items():
    rates = [row["tokens"] * 1e9 / t for t in row["ns"]]
    p(f"| {key} | {min(rates):.3f}–{max(rates):.3f} | " + " · ".join(map(str,row["ns"])) + " |")
p()
if "verification" in data:
    v = data["verification"]
    p("### Independent script rerun")
    p()
    p(f"One subsequent `ROUNDS=1` run reproduced the binary hashes and all 24 outputs. "
      f"Its raw record is `{v['path']}` under the temporary directory. This round is excluded "
      "from the five-trial summary. The unpadded Q7 comparison and the effect of hoisting the "
      "ASCII check on Pare change direction here. Both effects are sensitive to run conditions. "
      "The padded layouts still win against their matched native versions.")
    p()
    p("| Layout | Native tok/s | Pare tok/s |")
    p("|---|---:|---:|")
    for key in ["q8", "q8pad", "q7", "q7pad", "q7/hoist", "q7pad/hoist"]:
        mode, _, suffix = key.partition("/")
        native, pare = variants(mode)[2:4] if suffix else variants(mode)[:2]
        p(f"| {key} | {256e9/v['ns'][native]:.3f} | {256e9/v['ns'][pare]:.3f} |")
    p()
p("SHA-256 covers only the 256 predicted IDs in little-endian u32 format. The BOS column gives "
  "the first generated story delimiter, counting from one. The raw JSON contains the full sequences. "
  "The Rust logits are little-endian FP32, before argmax.")
p()
p("| Entry | BOS | ID SHA-256 | Logit SHA-256 |")
p("|---|---:|---|---|")
for key in outputs:
    a = r[key]
    bos = next((i for i,v in enumerate(a["ids"][6:],1) if v == 1), "—")
    p(f"| {key} | {bos} | `{a['ids_sha256']}` | `{a.get('logits_sha256','—')}` |")
p()
p("### Reproduction")
p()
p("From the repository root in WSL `ml-workstation`, run the following command. Allow about 1 GiB "
  "of temporary space. Run one instance at a time. The script uses the supplied release binary, "
  "nightly-2026-08-15, GNU binutils, GCC, Python 3, taskset and curl.")
p()
p("```sh")
p("BENCH_CPU=0 ROUNDS=5 benchmarks/real_llm_stories15m/run.sh")
p("```")
p()
p("The run writes `results.json`, `build.json`, logit traces, disassembly, the Pare lock, C sources, "
  "weights, binaries and `llm_report.md` under `/var/tmp/pare-real-llm/`. Use `SAVE_INITIAL=1` "
  "only to refresh the repository copy. Source and binary fingerprints follow.")
p()
p("```text")
p(f"{lock['source_sha256']}  kernels.rs")
for path, sha in build["hashes"].items():
    p(f"{sha}  {path.removeprefix(str(D) + '/')}")
p("```")
(D / "llm_report.md").write_text("\n".join(lines)+"\n")

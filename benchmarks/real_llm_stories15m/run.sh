#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/envs/simd-bridge/bin:$HOME/.cargo/bin:$PATH"
export RUSTUP_TOOLCHAIN=nightly-2026-08-15
export PYTHONDONTWRITEBYTECODE=1
BENCH_CPU=${BENCH_CPU:-0}
export BENCH_CPU
[[ "$BENCH_CPU" =~ ^[0-9]+$ ]] && taskset -c "$BENCH_CPU" true || exit 2
cd "$(dirname "$0")/../.."
export TMPDIR="$PWD/target/pare-real-llm"
B=benchmarks/real_llm_stories15m
mkdir -p "$TMPDIR"

fetch() {
    local file="$TMPDIR/$1" sha=$2 url=$3
    if [[ ! -f "$file" ]]; then
        curl --fail --location --retry 3 --silent --show-error "$url" -o "$file.part"
        echo "$sha  $file.part" | sha256sum -c -
        mv "$file.part" "$file"
    fi
    echo "$sha  $file" | sha256sum -c -
}
fetch stories15M.bin cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a \
    https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin
fetch tokenizer.bin 50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361 \
    https://github.com/karpathy/llama2.c/raw/master/tokenizer.bin
fetch run.c 9c4f2d5c6ae01b71726d1cc37530d71e60bff0ec7cc012565f16a43c1ca658bd \
    https://raw.githubusercontent.com/karpathy/llama2.c/master/run.c
fetch runq.c ba9cc681afca79f994f815dfeffc4a61c5b3ca8c5d4d4dcb75c8d375856ba548 \
    https://raw.githubusercontent.com/karpathy/llama2.c/master/runq.c

cargo build --quiet --locked --release --bin pare-fast
python3 -u "$B/build.py"
taskset -c "$BENCH_CPU" python3 -u "$B/bench.py"
python3 "$B/report.py"
# Preserve the published initial run unless explicitly refreshing it.
if [[ ${SAVE_INITIAL:-0} == 1 ]]; then
    cp "$TMPDIR/llm_report.md" "$B/initial_results.md"
fi
cat "$TMPDIR/llm_report.md"

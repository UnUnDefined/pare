"""Build pristine llama2.c CLIs and separate, matched 256-prediction C drivers."""
import ctypes as ct
import hashlib
import os
from pathlib import Path
import struct
import subprocess

D = Path(__file__).resolve().parents[2] / "target/pare-real-llm"
PROMPT = "Once upon a time,"
MODELS = {"run": "stories15M.bin", "runq": "stories15M_q80.bin"}
FLAGS = ["gcc", "-O3", "-march=native"]  # no OpenMP
_cli_check = {}


def export_q8():
    # Use runq.c's own quantize() for weights. The v2 format has ONE
    # global GS. Both 288 and 768 must be divisible by it.
    gs = 32
    lib = ct.CDLL(str(D / "quantize.so"))
    ct.c_int.in_dll(lib, "GS").value = gs

    class Tensor(ct.Structure):
        _fields_ = [("q", ct.c_void_p), ("s", ct.c_void_p)]

    lib.quantize.argtypes = (ct.POINTER(Tensor), ct.c_void_p, ct.c_int)
    lib.quantize.restype = None
    with (D / MODELS["run"]).open("rb") as src, (D / MODELS["runq"]).open("wb") as out:
        config = struct.unpack("<7i", src.read(28))
        if config != (288, 768, 6, 6, 6, 32000, 256):
            raise ValueError(f"expected a tied stories15M checkpoint, got {config}")
        d, h, layers, _, _, vocab, _ = config
        header = struct.pack("<I8iBi", 0x616B3432, 2, *config, 1, gs)
        out.write(header.ljust(256, b"\0"))
        # FP32 v0 interleaves matrix stacks with RMSNorm vectors.
        # Write RMSNorm first, then quantize each matrix independently.
        offsets = []

        def matrices(count, size):
            for _ in range(count):
                offsets.append((src.tell(), size))
                src.seek(size * 4, os.SEEK_CUR)

        matrices(1, vocab * d)
        out.write(src.read(layers * d * 4))
        matrices(4 * layers, d * d)
        out.write(src.read(layers * d * 4))
        matrices(3 * layers, d * h)
        out.write(src.read(d * 4))
        for offset, size in offsets:
            src.seek(offset)
            x = ct.create_string_buffer(src.read(4 * size), 4 * size)
            q = (ct.c_int8 * size)()
            s = (ct.c_float * (size // gs))()
            tensor = Tensor(ct.addressof(q), ct.addressof(s))
            lib.quantize(ct.byref(tensor), x, size)
            if min(s) <= 0:
                raise ValueError("unexpected zero group in stories15M")
            out.write(q)
            out.write(s)


# Driver is compiled into a separate file with TESTING defined, so upstream's
# main() is omitted. Never edit the downloaded CLI sources.
DRIVER = r"""
long long now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000000000LL + t.tv_nsec;
}

int main(int argc, char **argv) {
    Transformer m;
    Tokenizer tok;
    build_transformer(&m, argv[1]);
    if (m.config.seq_len != 256) return 1;
    build_tokenizer(&tok, "tokenizer.bin", m.config.vocab_size);
    int ids[512], n;
    if (strlen(argv[2]) > 250) return 1;
    encode(&tok, argv[2], 1, 0, ids, &n);
    if (n < 1 || n > 256) return 1;
    for (int p = 0; p < n - 1; ++p) forward(&m, ids[p], p);
    long long start = now_ns();
    for (int p = n - 1; p < n - 1 + 256; ++p) {
        float *logits = forward(&m, ids[p], p);
        ids[p+1] = sample_argmax(logits, m.config.vocab_size);
    }
    long long elapsed = now_ns() - start;
    fprintf(stderr, "%lld\n", elapsed);
    for (int i = 0; i < n + 256; ++i) fprintf(stderr, "%d ", ids[i]);
    fprintf(stderr, "\n");
    // Independently render the expected unmodified CLI output for verification.
    for (int i = 1; i <= 256 && ids[i] != 1; ++i)
        fprintf(stderr, "%s", decode(&tok, ids[i-1], ids[i]));
    fprintf(stderr, "\n");
    for (int i = 1; i < n + 256; ++i)
        if (ids[i] != 1) safe_printf(ids[i] == 2 ? "</s>" : decode(&tok, ids[i-1], ids[i]));
    free_tokenizer(&tok);
    free_transformer(&m);
    return 0;
}
"""


def rolling_source(name):
    # Keep RoPE absolute while limiting attention to the last 256 keys,
    # in chronological order, once the prompt plus output exceeds context.
    code = (D / (name + ".c")).read_text()
    changes = [
        ("loff + pos * kv_dim", "loff + (pos % 256) * kv_dim", 2),
        ("t <= pos;", "t <= pos && t < 256;", 2),
        ("loff + t * kv_dim", "loff + ((t + (pos < 256 ? 0 : pos - 255)) % 256) * kv_dim", 2),
        ("softmax(att, pos + 1);", "softmax(att, pos < 256 ? pos + 1 : 256);", 1),
    ]
    for old, new, count in changes:
        if code.count(old) != count:
            raise ValueError(f"unexpected {name}.c layout at {old}")
        code = code.replace(old, new)
    return code + DRIVER


def build():
    os.environ["TMPDIR"] = str(D)

    def gcc(*args):
        subprocess.run([*FLAGS, *args, "-lm"], cwd=D, check=True)

    gcc("-DTESTING", "-shared", "-fPIC", "runq.c", "-o", "quantize.so")
    export_q8()
    for name in MODELS:
        gcc(name + ".c", "-o", name + "-cli")
        (D / (name + "-rolling.c")).write_text(rolling_source(name))
        gcc("-DTESTING", name + "-rolling.c", "-o", name + "-rolling")


def run_reference(name, cpu):
    """Return the matched timing, or pass run-cli/runq-cli for the upstream metric."""
    base = name.removesuffix("-cli")
    cmd = ["taskset", "-c", str(cpu)]
    model = MODELS[base]
    if name != base:
        if base not in _cli_check:
            run_reference(base, cpu)
        tokens, expected = _cli_check[base]
        args = ["./" + name, model, "-t", "0", "-n", "256", "-i", PROMPT]
        proc = subprocess.run(cmd + args, cwd=D, capture_output=True, check=True)
        if proc.stdout != expected:
            raise ValueError(f"{name} output differs from matched prefix")
        rate = float(proc.stderr.split(b"achieved tok/s: ")[1])
        # CLI reports (pos - 1) / integer milliseconds * 1000, with 6 decimals.
        ms = round(tokens * 1000 / rate)
        if f"{tokens / ms * 1000:.6f}" != f"{rate:.6f}":
            raise ValueError("cannot recover exact upstream millisecond timing")
        return dict(tokens=tokens, elapsed_ns=ms * 1_000_000, text=proc.stdout.decode(),
                    ids=None, reported_tps=rate)

    args = ["./" + base + "-rolling", model, PROMPT]
    proc = subprocess.run(cmd + args, cwd=D, capture_output=True, check=True)
    elapsed, numbers, expected = proc.stderr.split(b"\n", 2)
    ids = list(map(int, numbers.split()))
    # CLI stops on BOS and times positions 1 through pos-1, including
    # remaining forced prompt passes and any terminating forward.
    stop = next((i for i in range(1, 257) if ids[i] == 1), 256)
    _cli_check[base] = stop - 1, expected
    return dict(tokens=256, elapsed_ns=int(elapsed), text=proc.stdout.decode(), ids=ids)


def contract_check(name, cpu):
    """Untimed cross-language check. Match Rust's explicit FMA policy and save raw logits."""
    rust = {"run": "fp32", "runq": "q8g32"}[name]
    stem = name + "-contract-off"
    code = rolling_source(name)
    edits = [
        ("xb[i] += a * v[i];", "xb[i] = fmaf(a, v[i], xb[i]);"),
        ("long long start = now_ns();",
         'FILE *trace = fopen(argv[3], "wb"); if (!trace) return 1;'),
        ("ids[p+1] = sample_argmax(logits, m.config.vocab_size);",
         "ids[p+1] = sample_argmax(logits, m.config.vocab_size);\n"
         "        if (fwrite(logits, sizeof(float), 32000, trace) != 32000) return 1;"),
        ("long long elapsed = now_ns() - start;",
         "if (fclose(trace)) return 1; long long elapsed = 0;"),
    ]
    for old, new in edits:
        if code.count(old) != 1:
            raise ValueError(f"unexpected {name} diagnostic layout at {old}")
        code = code.replace(old, new)
    (D / (stem + ".c")).write_text(code)
    subprocess.run([*FLAGS, "-ffp-contract=off", "-DTESTING", stem + ".c", "-o", stem, "-lm"],
                   cwd=D, check=True, env={**os.environ, "TMPDIR": str(D)})
    trace = D / (stem + ".logits")
    args = ["taskset", "-c", str(cpu), "./" + stem, MODELS[name], PROMPT, trace]
    proc = subprocess.run(args, cwd=D, capture_output=True, check=True)
    ids = list(map(int, proc.stderr.split(b"\n", 2)[1].split()))
    data = trace.read_bytes()
    if len(data) != 256 * 32000 * 4 or len(ids) != 262:
        raise ValueError("incomplete C diagnostic")
    return dict(ids=ids, text=proc.stdout.decode(), logits_sha256=hashlib.sha256(data).hexdigest(),
                logits_equal=data == (D / (rust + "-native.logits")).read_bytes())


if __name__ == "__main__":
    build()

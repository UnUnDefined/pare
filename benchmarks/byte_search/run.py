"""Compile matched byte-search controls and audit the linked scanner bytes."""
from pathlib import Path
import os
import subprocess
import sys

here = Path(__file__).resolve().parent
root = here.parents[1]
shootout = here.parent / "real_crates_shootout"
sys.path[:0] = [str(shootout), str(root / "tools")]
import audit

out = here / ".build"
out.mkdir(exist_ok=True)
os.chdir(here)
os.sched_setaffinity(0, {int(os.environ.get("BENCH_CPU", "0"))})
os.environ["RUSTUP_TOOLCHAIN"] = "nightly-2026-08-15"
tool = root / "target/release/pare-fast"
source = shootout / "src/kernels.rs"
narrow = out / "narrow.rs"
narrow.write_text(source.read_text().replace("pare_index_delim2", "index32"))
for path, folder, width in [
    (source, "current", "auto"),
    (here / "search.rs", "pare", "auto"),
    (narrow, "narrow", "32"),
]:
    subprocess.run([tool, path, "--out", out / folder, "--index-width", width], check=True)

flags = ["rustc", "-C", "opt-level=3", "-C", "target-cpu=native"]
mem = next((shootout / "target/cargo-home/registry/src").glob("*/memchr-2.8.4/src/lib.rs"))
subprocess.run([*flags, "--edition=2021", "--crate-type=rlib", "--crate-name", "memchr",
                "--cfg", 'feature="std"', "--cfg", 'feature="alloc"', mem,
                "-o", out / "libmemchr.rlib"], check=True)
exe = out / "measure"
subprocess.run([*flags, "--edition=2024", "main.rs", "--extern",
                "memchr=.build/libmemchr.rlib", "-o", exe], check=True)
binary = exe.read_bytes()
for folder, path, function, key in [
    ("pare", here / "search.rs", "first3", "bytes:find_first_delim3"),
    ("current", source, "pare_find_delim4", "bytes:find_first_delim4"),
    ("current", source, "pare_index_delim2", "stage1:index_delim2_u32"),
    ("narrow", narrow, "index32", "stage1:index_delim2_u32"),
]:
    audit.check_linked(out / folder, path, function, key, binary, paired=function == "pare_index_delim2")
samples = out / "samples.csv"
with samples.open("w") as f:
    subprocess.run([exe], check=True, stdout=f)
subprocess.run([sys.executable, "summarize.py", samples], check=True)

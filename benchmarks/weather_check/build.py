"""Rebuild from the local Pare checkout. Run on x86-64 Linux with Python 3."""
from pathlib import Path
import sys, os, hashlib, statistics, subprocess, re, shutil
from collections import defaultdict

root=Path(__file__).resolve().parents[2]
bench=root/'benchmarks'
v10=bench/'official_1brc_json'
v11=bench/'official_v1_1_leap'
out=Path(__file__).resolve().parent/".build"
out.mkdir(exist_ok=True)
os.chdir(out)
os.sched_setaffinity(0,{int(os.environ.get("BENCH_CPU","0"))})
os.environ.update(RUSTUP_TOOLCHAIN="nightly-2026-08-15",PATH=str(Path.home()/".cargo/bin")+":"+os.environ["PATH"])
def run(*cmd):
    subprocess.run(cmd,check=True)
src=(v10/"main.rs").read_text()
leap=(v11/"main.rs").read_text()
names=re.findall(r'b"([^"]+)"',leap.split('const STATIONS:')[1].split('];')[0])
bins=defaultdict(list)
for name in names:
    bins[(ord(name[0])*31 ^ ord(name[-1]) ^ len(name))&63].append(name)
print(len(names),"v1.1 station names,",len(bins),"distinct buckets.",flush=True)
print({k:v for k,v in bins.items() if len(v)>1},flush=True)
for path in [v10/'stations.txt',v10/'corpus.rs',v10/'kernels.rs',v11/'kernels.rs',v10/'main.rs',v11/'main.rs']:
    print(hashlib.sha256(path.read_bytes()).hexdigest(),path,flush=True)
for fn in ['corpus.rs','stations.txt','kernels.rs']:
    shutil.copyfile(v10/fn,fn)
shutil.copyfile(v11/'kernels.rs','new_kernels.rs')
run(root/'target/release/pare-fast','kernels.rs','--out','old')
run(root/'target/release/pare-fast','new_kernels.rs','--out','new')
Path("legacy.rs").write_text(Path("new_kernels.rs").read_text().replace("v11_index_delim2", "index32"))
run(root/'target/release/pare-fast','legacy.rs','--index-width','32','--out','legacy')
prefix=r'''#![allow(dead_code)]
#[cfg(not(all(target_arch="x86_64",target_os="linux",target_feature="avx2",target_feature="bmi1")))]
compile_error!("Requires x86-64 Linux with AVX2 and BMI1");
use std::{fmt::Write, hint::black_box, time::Instant};
mod corpus;
mod kernels;
mod new_kernels;
#[path="old/find_delim4.rs"] mod pare;
#[path="new/v11_index_delim2.rs"] mod batched;
#[path="legacy/index32.rs"] mod legacy;
'''
prefix += src[src.index('const WEATHER'):src.index('fn ascii<')]
prefix += src[src.index('fn fnv1a'):src.index('// Each invocation')]
# Compare current and old indexers with both downstream implementations. The generator,
# report renderer and oracle remain identical across all twelve methods.
update=src[src.index('        let mut slot = fnv1a'):src.index('    }\n    table.retain')]
template=(out.parent/'methods.rs.in').read_text()
Path('weather.rs').write_text(prefix+template.replace('/*update*/',update))
mem=next((bench/'real_crates_shootout/target/cargo-home/registry/src').glob('*/memchr-2.8.4/src/lib.rs'))
flags=['-C','opt-level=3','-C','target-cpu=native']
run('rustc','-vV')
run('rustc','--edition=2021',*flags,'--crate-type=rlib','--crate-name','memchr',
    '--cfg','feature="std"','--cfg','feature="alloc"',mem,'-o','libmemchr.rlib')
run('rustc','--edition=2024',*flags,'weather.rs','--extern','memchr=libmemchr.rlib','-o','weather')
sys.path[:0] = [str(bench/"real_crates_shootout"), str(root/"tools")]
import audit
binary = Path("weather").read_bytes()
audit.check_linked(Path("new"), Path("new_kernels.rs"), "v11_index_delim2",
                   "stage1:index_delim2_u32", binary, paired=True)
audit.check_linked(Path("legacy"), Path("legacy.rs"), "index32", "stage1:index_delim2_u32", binary)
audit.check_linked(Path("old"), Path("kernels.rs"), "find_delim4", "bytes:find_first_delim4", binary)
run('./weather')
rows=defaultdict(list)
for line in Path("samples.tsv").read_text().splitlines()[1:]:
    rnd,slot,name,ns=line.split()
    rows[name].append(int(ns)/1e6)
assert len(rows) == 12 and all(len(v) == 24 for v in rows.values())
assert Path('stations-output.txt').read_bytes() == (out.parent / 'stations-output.txt').read_bytes()
for name,v in rows.items():
    q1,median,q3=statistics.quantiles(v,method='inclusive')
    print(f"{name:18}  n={len(v)}  median {median:7.3f} ms    IQR {q1:7.3f} to {q3:7.3f}    time / fast Pare {median/statistics.median(rows['fast_pare_batch']):.3f}x")

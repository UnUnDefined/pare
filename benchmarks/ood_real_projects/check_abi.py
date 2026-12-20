#!/usr/bin/env python3
"""Test pending adapters against real rlibs using untimed, counted scalar test doubles.

Never emits certificates, plans, reports, cache entries or performance numbers.
Run after run_ood.py. Only the real certificate store can enable a benchmark.
"""

import json
import re
import subprocess
import tempfile
from pathlib import Path

from build import work
from pare_wrap_gen import ADAPTERS, HAM, adapter, leaf_name

COMMON = """
use std::sync::atomic::{AtomicUsize,Ordering::Relaxed};
static CALLS: AtomicUsize = AtomicUsize::new(0);
"""
PNG = """
fn main() {
    use png::{benchable_apis::unfilter, Filter::*};
    assert!(is_x86_feature_detected!("avx2"));
    for f in [NoFilter,Sub,Up,Avg,Paeth] {
        for b in [1u8,2,3,4,6,8] {
            for pixels in [8usize,4096] {
                let n = pixels*b as usize;
                let prev = vec![0u8;n];
                let mut row = vec![1u8;n];
                let before = CALLS.load(Relaxed);
                unfilter(f,b,&prev,&mut row);
                let selected = f == Sub && b <= 4 && n >= 256;
                assert_eq!(CALLS.load(Relaxed)-before,selected as usize);
                if f == Sub {
                    for (i,v) in row.iter().enumerate() {
                        assert_eq!(*v,(1+i/b as usize) as u8);
                    }
                }
            }
        }
    }
}
"""
BIO = """
fn main() {
    use bio::alignment::distance;
    assert!(is_x86_feature_detected!("avx2"));
    std::panic::set_hook(Box::new(|_| {}));
    for f in [distance::hamming,distance::simd::hamming] {
        for n in [8,255,256,5000] {
            let a = vec![65u8;n];
            let b = vec![67u8;n];
            let before = CALLS.load(Relaxed);
            assert_eq!(f(&a,&b),n as u64);
            assert!(std::panic::catch_unwind(|| f(&a,&b[1..])).is_err());
            assert_eq!(CALLS.load(Relaxed)-before,(n>=256) as usize);
        }
    }
}
"""


def stub(key):
    if key == HAM:
        return f"""
unsafe fn {leaf_name(key)}(p:*const u8,q:*const u8,n:usize) -> u64 {{
    CALLS.fetch_add(1,Relaxed);
    (0..n).filter(|&i| *p.add(i) != *q.add(i)).count() as u64
}}
"""
    return f"""
unsafe fn {leaf_name(key)}(p:*mut u8,n:usize) {{
    CALLS.fetch_add(1,Relaxed);
    for i in {key[-1]}..n {{ *p.add(i) = (*p.add(i)).wrapping_add(*p.add(i-{key[-1]})); }}
}}
"""


def check(project, features, kinds, main):
    target = work(project, features)
    build = json.loads((target / "build.json").read_bytes())
    flags = build["flags"][:-1]
    ir = Path(build["ir"]).read_text()
    keys = set()
    src = COMMON + main
    for i, kind in enumerate(kinds):
        _, suffix, _, _, leaves = ADAPTERS[kind]
        (sym,) = re.findall(r"(?m)^define (?!internal).*?@(_R\w+" + suffix + r")\(", ir)
        flags += [f"-Clink-arg=-Wl,--wrap={sym}"]
        src += adapter({"symbol": sym, "adapter": kind, "threshold": 256, "certificates": leaves}, i)
        keys.update(leaves)
    src += "".join(stub(k) for k in sorted(keys))
    with tempfile.TemporaryDirectory(dir=target) as d:
        exe = Path(d) / "abi"
        subprocess.run(["rustc", *flags, "-", "-o", exe], input=src, text=True, check=True)
        subprocess.run([exe], check=True)
    print(project, "adapter routing and original fallbacks passed (scalar test doubles)")


if __name__ == "__main__":
    check("image-png", "benchmarks", ["png_sub"], PNG)
    check("rust-bio", "", ["hamming", "simd_hamming"], BIO)

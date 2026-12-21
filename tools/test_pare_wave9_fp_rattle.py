"""Native differential and proof replay suite for Wave 9."""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pare_wave9_fp_rattle as wave


def harness(kind):
    op, w, lanes, suf = wave.shape(kind)
    ty = f"f{w}"
    dot = op == "dot"
    reduction = op not in wave.MAPS
    ref = {
        "scale": "mul(x, alpha)",
        "add_inplace": "add(y, x)",
        "axpy_exact": "add(y, mul(x, alpha))",
        "sum": "add(y, x)",
        "dot": "fma(x, b[i], y)",
    }[op]
    native = {
        "scale": "x * alpha",
        "add_inplace": "y + x",
        "axpy_exact": "y + x * alpha",
        "sum": "y + x",
        "dot": "y + x * b[i]",
    }[op]
    args = "a.as_ptr(), " + ("b.as_ptr(), " if dot else "") + "n"
    if not reduction:
        args = "d.as_mut_ptr(), " + args + ("" if op == "add_inplace" else ", alpha")
    check = f"""
        let mut expected = d.clone();
        for i in 0..n {{
            let (x,y) = (a[i],d[i]);
            expected[i] = {ref};
        }}
        unsafe {{ KERNEL({args}) }};
        assert!(d.iter().zip(&expected).all(|(x,y)| x.to_bits()==y.to_bits()),"n={{n}} round={{r}}");
    """
    if not reduction:
        # Exercise the separate one-area theorem on exactly equal pointers.
        same_args = args.replace("a.as_ptr()", "d.as_ptr()")
        check += f"""
        let mut d = a.clone();
        let mut expected = a.clone();
        for i in 0..n {{
            let (x, y) = (a[i], a[i]);
            expected[i] = {ref};
        }}
        unsafe {{ KERNEL({same_args}) }};
        assert!(d.iter().zip(&expected).all(|(x,y)| x.to_bits()==y.to_bits()),"same n={{n}} round={{r}}");
        """
    if reduction:
        check = f"""
        let mut sums = [0.0 as F; {lanes*4}];
        let end = n / sums.len() * sums.len();
        for i in 0..end {{
            let j=i%sums.len();
            let (x,y)=(a[i],sums[j]);
            sums[j]={ref};
        }}
        for j in 0..{lanes} {{
            sums[j]=add(add(sums[j],sums[j+{lanes}]),add(sums[j+{lanes*2}],sums[j+{lanes*3}]));
        }}
        let mut half = {lanes//2};
        while half>0 {{
            for j in 0..half {{ sums[j]=add(sums[j],sums[j+half]); }}
            half/=2;
        }}
        let mut y=sums[0];
        for i in end..n {{ let x=a[i]; y={ref}; }}
        assert_eq!(unsafe {{ KERNEL({args}) }}.to_bits(),y.to_bits(),"n={{n}} round={{r}}");
        """
    return f"""
type F={ty};
// Ordered scalar instructions keep both NaN payloads observable. LLVM
// may commute the operands of a Rust expression when selecting registers.
fn add(mut a:F,b:F)->F {{
    unsafe {{ core::arch::asm!("vadds{suf} {{a}}, {{a}}, {{b}}",a=inout(xmm_reg) a,b=in(xmm_reg) b,options(nomem,nostack)); }}
    a
}}
fn mul(mut a:F,b:F)->F {{
    unsafe {{ core::arch::asm!("vmuls{suf} {{a}}, {{a}}, {{b}}",a=inout(xmm_reg) a,b=in(xmm_reg) b,options(nomem,nostack)); }}
    a
}}
fn fma(a:F,b:F,mut c:F)->F {{
    unsafe {{ core::arch::asm!("vfmadd231s{suf} {{c}}, {{a}}, {{b}}",a=in(xmm_reg) a,b=in(xmm_reg) b,c=inout(xmm_reg) c,options(nomem,nostack)); }}
    c
}}
#[unsafe(no_mangle)]
#[inline(never)]
fn native(a:&[F], b:&[F], d:&mut [F], alpha:F)->F {{
    assert_eq!(a.len(), b.len()); assert_eq!(a.len(),d.len());
    let mut y=0.0;
    for i in 0..a.len() {{
        let x=a[i];
        {f'y={native};' if reduction else f'let y=d[i]; d[i]={native};'}
    }}
    y
}}
fn main() {{
    let special=[0.0,-0.0,1.0,-1.0,F::MAX,F::MIN,F::MIN_POSITIVE,F::from_bits(1),
        -F::from_bits(1),F::INFINITY,F::NEG_INFINITY,F::from_bits(F::NAN.to_bits()+13),
        -F::from_bits(F::NAN.to_bits()+27),F::from_bits(F::INFINITY.to_bits()+11)];
    for n in (0..=67).chain([127,128,129,1025]) {{
      for r in 0..32 {{
        let values=|seed| words(n+4,seed).into_iter().enumerate().map(|(j,x)| {{
            if r<14 {{special[(j*3+r*seed as usize)%special.len()]}}
            else if r<24 {{F::from_bits(x as u{w})}}
            else {{(x as i64 as F)*1e-19}}
        }}).collect::<Vec<_>>();
        let (a,b,mut d)=(values(13),values(17),values(19));
        let alpha=if r<14 {{special[r]}} else {{-1.0000003}};
        {check}
      }}
    }}
    println!("differential=passed");
    if std::env::args().any(|s|s=="--bench") {{
      for n in [1024,4096,65536] {{
        let alpha=black_box(1.000001);
        let (mut x,mut y)=(vec![0.75 as F;n+16],vec![1.25 as F;n+16]);
        let (a,b)=(aligned(&mut x,n),aligned(&mut y,n));
        let (mut u,mut v)=(vec![0.5 as F;n+16],vec![0.5 as F;n+16]);
        let (base,d)=(aligned(&mut u,n),aligned(&mut v,n));
        paired("rust", n, ||native(black_box(a),black_box(b),black_box(base),alpha),
            ||unsafe {{ {"KERNEL("+args+")" if reduction else "KERNEL("+args+"); 0.0"} }});
      }}
    }}
}}
"""


class Wave9Tests(unittest.TestCase):
    def test_replay_linked_proofs_and_controls(self):
        import json
        import os
        import subprocess
        import tempfile

        catalog = wave.archive.checked()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "fresh"
            verified = wave.run(root)
            rejected = 0
            for kind, cert in zip(wave.KINDS, verified, strict=True):
                d = root / kind
                self.assertEqual(cert, catalog["fp:" + kind])
                self.assertEqual(cert["axioms"], [])
                meta = json.loads((d / "verification.json").read_text())
                self.assertEqual(meta["symbol_sha256"], cert["bytes_sha256"])
                controls = meta["controls"]
                self.assertTrue(all(c["both"] == c["proved"] == "TypeMismatch" for c in controls))
                rejected += len(controls)
                model = json.loads((d / "uica.json").read_text())
                self.assertEqual(model["sha256"], cert["bytes_sha256"])
                self.assertGreater(model["cycles_per_128B"], 0)
                cpu = min(os.sched_getaffinity(0))
                log = subprocess.check_output(
                    ["taskset", "-c", str(cpu), d / "bench", "--bench"], text=True
                )
                results = [s for s in log.splitlines() if s.startswith("baseline=")]
                self.assertEqual(len(results), 3)
                for s in results:
                    self.assertGreater(float(s.split("speedup=")[1]), 0)
                    print(kind, s)
            self.assertGreaterEqual(rejected, 20)

    def test_instruction_contracts(self):
        from iced_x86 import Decoder, Mnemonic

        for kind in wave.KINDS:
            op, w, _, _ = wave.shape(kind)
            cert = wave.archive.checked()["fp:" + kind]
            ins = list(Decoder(64, bytes.fromhex(cert["bytes_hex"])))
            self.assertEqual([i.mnemonic for i in ins[-2:]], [Mnemonic.VZEROUPPER, Mnemonic.RET])
            self.assertFalse(any(i.is_invalid for i in ins))
            self.assertEqual(sum(str(i).startswith("vfmadd") for i in ins), 5 if op == "dot" else 0)
            if op not in wave.MAPS:
                m = "vfmadd231" if op == "dot" else "vadd"
                m += "ps" if w == 32 else "pd"
                for j in range(4):
                    self.assertTrue(any(str(i).startswith(f"{m} ymm{j},") for i in ins))


if __name__ == "__main__":
    unittest.main()

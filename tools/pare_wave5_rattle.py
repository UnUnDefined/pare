"""Generate and dual-check the seeded, in-place wrapping word scan.

Run verify with a fresh --out directory, then bench or export with that
same directory. Both actions re-audit the checked ELF and object bytes.
"""

import argparse
import importlib
from pathlib import Path

import pare_cert_archive as archive
import pare_cert_store as store
import pare_scan_rattle as scan
import pare_series_rattle as shared
import pare_wave3_rattle as wave3
import pare_wave4_rattle as wave4

KIND = "prefix_sum_u32_seeded"
KEY = "scan:" + KIND
ROOT = wave4.ROOT


def abi(kind):
    if kind != KIND:
        raise ValueError(kind)
    return "dst: *mut u32, len: usize, seed: u32 -> u32"


def instructions(kind):
    # Reuse the four independent local scans. Only the final vpaddd per
    # group depends on the preceding carry. Consume EDX before reusing it.
    ops = scan.scan_code()
    ops[ops.index("vmovd 1 rax")] = "vmovd 1 rdx"
    ops.insert(ops.index("vmovd 1 rdx") + 1, "vpbroadcast size32 1 (vreg 1)")
    ops[ops.index("jcc below 1")] = "jcc below 5"
    # Finish up to three vectors. Use separate temporary registers so
    # each mutation targets a unique instruction in this loop.
    addr = "(indexed rdi rax size32 0)"
    cleanup = [
        "label 5", "lea rcx (at rax 8)", "cmp rcx (reg rsi)", "jcc above 1",
        f"vmov 4 (vaddress {addr})",
        "vpsll size64 6 4 32", "vpadd size32 4 4 (vreg 6)",
        "vpshufb 6 4 (vreg 8)", "vpadd size32 4 4 (vreg 6)",
        "vpshufd 6 4 255", "vinsert 6 0 6", "vpadd size32 4 4 (vreg 6)",
        "vpermd 3 2 (vreg 4)", "vpadd size32 4 4 (vreg 1)",
        "vpadd size32 1 1 (vreg 3)", f"vstore {addr} 4",
        "mov rax (reg rcx)", "jmp 5",
    ]
    start = ops.index("label 1")
    ops[start:start] = cleanup
    return ["cmp rsi (imm 0)", "jcc equal 3", *ops[:-1],
            "narrow (mov rax (reg rdx))", "label 4", "ret"]


def mutations(kind):
    yield "seed", "implements", "vmovd 1 rdx", "vmovd 1 rax"
    yield "empty", "implements", "jcc equal 3", "jcc equal 4"
    yield "lane", "implements", "narrow (mov rdx (imm 7))", "narrow (mov rdx (imm 6))"
    yield "shift", "cleanup", "vpsll size64 6 4 32", "vpsll size64 6 4 31"
    yield "batch", "blocks", "add rax (imm 32)", "add rax (imm 24)"
    yield "carry", "cleanup", "vpadd size32 1 1 (vreg 3)", "vpadd size32 1 0 (vreg 3)"
    yield "wrap", "cleanup", "vpadd size32 4 4 (vreg 1)", "vpadd size16 4 4 (vreg 1)"
    yield "tail", "singles", "cmp rax (reg rsi)", "cmp rax (reg rax)"
    yield "return", "singles", "narrow (mov rax (reg rdx))", "narrow (mov rax (imm 0))"


def proof():
    # The per-vector lane identities are seed-independent. Specialize the
    # existing prefix induction at an arbitrary initial word, leaving each
    # local eight-lane sum based at zero.
    lemmas, rest = scan.SCAN_PROOF.split("small : (f :")
    lemmas = (lemmas.replace("Argument, Implements", "Argument, Implements, by_value")
              .replace("registers_at, saved", "registers_at, saved, word")
              .replace("use none", "use some")
              .replace("use refl, sym", "use ap, refl, sym"))
    progress, loops = rest[rest.index("mod _ (dst"):].split("    this = job")
    progress = (progress.replace("(dst : List ℕ)", "(dst : List ℕ) (seed : ℕ)")
                .replace("total = prefix input 0", "total = prefix input (seed % 2 ^ 32)")
                .replace("small input i", "small input seed i")
                .replace("step input 0", "step input (seed % 2 ^ 32)")
                .replace("size32) dst ]", "size32) dst, by_value (unsigned size32) seed ]"))
    tail, batch = loops[loops.index("    singles :"):].split("    blocks :")
    tail = (tail.replace("step input 0", "step input (seed % 2 ^ 32)")
            .replace("wanted j bound), tt)),", "wanted j bound), tt))),")
            .replace("run (p.kept, tt,", """let end : i ≡ length dst = grind_qf in
            run (run (p.kept, (rw (mod-mod) (acc ∙ ap total end)),"""))
    batch = "    blocks :" + batch.split("  pub implements")[0]
    batch = (batch.replace("finish (i + 8 + 8 + 8 + 8) _ _",
                           "cleanup (suc (length dst)) (i + 8 + 8 + 8 + 8) _ _ omega")
             .replace("(rw (z, m) (result.acc 0 omega))", "z m last (rw (z, m) result.acc)"))
    return lemmas + """
small : (f : ℕ → ℕ) (seed n : ℕ) → prefix f (seed % 2 ^ 32) n < 2 ^ 32
unfolding prefix
small f seed zero = omega
small f seed (suc n) = omega

""" + progress + """    this = job code call (some (word size32 (total (length dst)))) e

""" + tail + CLEANUP + batch + IMPLEMENTS


CLEANUP = """
    cleanup : (fuel i : ℕ) (s : Registers) (c : Contents)
        → length dst < i + fuel
        → Progress e i s c → s.vector 0 ≡ 0 → s.vector 8 ≡ mask
        → ((k : ℕ) → k < 8 → at32 (s.vector 2) k ≡ 7)
        → ((k : ℕ) → k < 8 → at32 (s.vector 1) k ≡ total i)
        → From this 5 s c
    cleanup zero i s c fuel p z m last acc = absurd (omega p.regs)
    cleanup (suc left) i s c fuel p z m last acc =
        let regs = p.regs in
        run (λ short.
            finish i _ _ (record { kept = p.kept; regs = regs; filled = p.filled }) (acc 0 omega),
          λ more.
            let room : i + 8 ≤ length dst = grind_qf in
            let result = part i (s.vector 1) (s.vector 2) (c 0) last
                (record { acc = acc; filled = p.filled }) in
            within 0 i omega (within 0 i omega (
              cleanup left (i + 8) _ _ omega
                (record { kept = p.kept; regs = omega; filled = rw (z, m) result.filled })
                z m last (rw (z, m) result.acc))))

"""

IMPLEMENTS = """
  pub implements : Implements body arguments (some (unsigned size32))
      (λ y left. (y ≡ total (length dst)) ×
          ((i : ℕ) → i < length dst → get_or left.0 i 0 ≡ wanted i))
  unfolding prefix lane joined
  implements = record {
    result = total (length dst);
    left = (tabulated (length dst) wanted, tt);
    is_valid = (small input seed (length dst), ((length-tabulated _ _, λ i bound.
        rw (get_or-tabulated _ wanted i bound) (small input seed (i + 1))), tt));
    is_allowed = (refl, get_or-tabulated _ wanted);
    is_only = λ _ others valid each.
        let same = is_tabulated _ wanted others.0 valid.1.0.0 each.1 in (each.0, λ i. (same i, tt));
    computes = begin omega λ e known.
        let h = known.passes in
        let init : e.general rdx % 2 ^ 32 ≡ seed = h.1.1.0 in
        (λ empty.
            let end : length dst ≡ 0 = grind_qf in
            run (run (refl, (rw end omega), (λ j bound. absurd omega, tt))),
         λ nonempty.
            (λ short.
                cleanup e omega (suc (length dst)) 0 _ _ omega
                    (record { kept = refl; regs = omega; filled = unfilled })
                    refl refl (λ k bound. rw (lane-joined size32 k 8 _ bound))
                    (λ k bound. rw (lane-joined size32 k 8 _ bound) omega),
             λ enough.
                blocks e omega (suc (length dst)) 0 _ _ omega grind_qf
                    (record { kept = refl; regs = omega; filled = unfilled })
                    refl refl (λ k bound. rw (lane-joined size32 k 8 _ bound))
                    (λ k bound. rw (lane-joined size32 k 8 _ bound) omega)));
  }
"""


def modules(kind):
    return {"Code": shared.code_module(instructions(kind)), "Proof": proof()}


def bridge(kind):
    return shared.BRIDGE + """from Prim.Native.Nat use ◌*◌
from Rattle.Proof use arguments, implements, wanted, prefix
from RattleAssembly.Body use passed
from native.List use get_or, length
from std.List use List, [], ◌∷◌
""" + shared.ENCODING + """
pub record Layout (e : Entry) (dst : List ℕ) (seed : ℕ) : Type 0 where
  dst_end : e.general rdi + 4 * length dst < 2 ^ 64
  dst_size : 4 * length dst < 2 ^ 63
  count : e.general rsi ≡ length dst
  init : e.general rdx % 2 ^ 32 ≡ seed
  alignment : e.general rsp % 16 ≡ 8
  frame : 1024 ≤ e.general rsp
  stack_end : e.general rsp + 8 < 2 ^ 64

pub bridge : (dst : List ℕ) (seed : ℕ)
    → (assemble false body.code ≡ some [ LINKED_BYTES ])
    × ((e : Entry) (after : List ℕ) → Layout e dst seed
        → Passes e (passed (arguments dst seed) (after, tt)) 0 0)
    × Implements body (arguments dst seed) (some (unsigned size32))
        (λ y left. (y ≡ prefix (λ j. get_or dst j 0) (seed % 2 ^ 32) (length dst)) ×
            ((i : ℕ) → i < length dst → get_or left.0 i 0 ≡ wanted dst seed i))
bridge dst seed = (encoding,
    (λ e after h. ((h.dst_end, h.dst_size), (h.count, (h.init,
        (h.alignment, h.frame, (omega h.stack_end, omega)))))),
    implements dst seed)
"""


def export(root):
    factory = importlib.import_module(Path(__file__).stem)
    cert = wave4.harvest(root / KIND, "scan", KIND, factory)
    existing = archive.checked()
    if KEY in existing and existing[KEY] != cert:
        raise ValueError(f"conflicting certificate for {KEY}")
    store.write_store(wave4.STORE.parent, {**existing, KEY: cert})
    archive.checked()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "bench", "export"))
    parser.add_argument("--out", type=Path, default=ROOT / "target/wave5")
    parser.add_argument("--cpu", type=int, default=0)
    args = parser.parse_args()
    root = args.out.resolve()
    factory = importlib.import_module(Path(__file__).stem)
    if args.action == "verify":
        wave4.verify(root, "scan", KIND, factory)
    elif args.action == "bench":
        wave4.harvest(root / KIND, "scan", KIND, factory)
        wave3.benchmark(root / KIND, args.cpu)
    else:
        export(root)


if __name__ == "__main__":
    main()

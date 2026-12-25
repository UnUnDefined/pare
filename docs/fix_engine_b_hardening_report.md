# Engine B and safe prefix hardening

Track 14 · 2026-12-25 · `feat/fix-engine-b-and-vec-prefix` · base `db69db4c7fc09f723b80e1119f8ffc1bff583614`

## Verification

**115 passed, 1 skipped, 0 failed.** The only skip was `Binary.test_the_benchmark_programs_have_the_proved_bytes`. The test found no prebuilt benchmark program with a corresponding log and plan. The independent byte comparison on the test library passed.

| Suite | Passed | Skipped | Failed | Time (s) |
|---|---:|---:|---:|---:|
| `tools/test_evis_engine_b_planners_hardening.py` | 55 | 0 | 0 | 24.464 |
| `tools/test_pare_opt_x86.py --full` | 27 | 1 | 0 | 739.668 |
| `tools/test_pare_opt_vec.py` | 33 | 0 | 0 | 28.926 |
| **Total** | **115** | **1** | **0** | |

All 29 kernel proof records passed for the standalone x86 plugin in the full suite and for `libevis.so` in a separate gated `proofs.ensure()` run. The full x86 suite checked 21 CRC polynomials, the x86 model, deliberately broken kernels, both fat-LTO paths and sanitizer runs. A separate ASan/UBSan run of `pare_opt_vec.sanitize.main([])` with `EVIS_USE_LIBEVIS=1` used only `micro.rs`. Across seven invocations of `opt` the driver recorded 330 loop attempts, zero sanitizer errors and zero crashes.

Each suite ran separately under `python3 tools/evis_slot.py --slots 2 --` with `/home/micah/envs/simd-bridge/bin/python3 -B`, `RUSTUP_TOOLCHAIN=nightly-2026-08-15-x86_64-unknown-linux-gnu` and a worktree-local proof cache. Counts are for the final run of each suite. Individual solver queries, repeated runs and the 29 x86 kernel proof records are excluded from the test totals.

The two older suites import benchmark modules at startup. To keep the benchmark directory closed, a Python launcher disabled that search path and supplied two in-memory modules. The x86 tests used the real contract builder and `evis_cli.driver.CONTRACT` flags with the Linux x86-64 target. The vector tests used only `micro.rs` and did not call either benchmark module. The launcher executed both original test files without changing their assertions, test lists or skip conditions.

<details>
<summary>Reproduce the two older suites from the worktree root</summary>

```bash
export RUSTUP_TOOLCHAIN=nightly-2026-08-15-x86_64-unknown-linux-gnu
export PATH="/home/micah/envs/simd-bridge/bin:$HOME/.cargo/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p target
export TMPDIR="$(mktemp -d "$PWD/target/verify-engine-b-XXXXXXXX")"
export PARE_X86_TEST_WORK="$(basename "$TMPDIR")/x86"
export EVIS_PROOF_CACHE="$TMPDIR/cache" EVIS_CACHE_KEY="$TMPDIR/key" EVIS_CPP_CACHE="$TMPDIR/cpp"
run_suite() {
    python3 tools/evis_slot.py --slots 2 -- /home/micah/envs/simd-bridge/bin/python3 -B -c '
import runpy, sys, types
from pathlib import Path
tools = Path.cwd() / "tools"
sys.path.insert(0, str(tools))
sys.path_importer_cache[str(tools / "pare_bench")] = None
sys.modules["corpus"] = types.ModuleType("corpus")
rb = sys.modules["runtime_bench"] = types.ModuleType("runtime_bench")
if sys.argv[1].endswith("_x86.py"):
    from pare_alive2 import pipeline
    from evis_cli import driver
    rb.MODES = driver.CONTRACT
    rb.TRIPLE = "x86_64-unknown-linux-gnu"
    rb.plugin = pipeline.plugin
sys.argv.pop(0)
runpy.run_path(sys.argv[0], run_name="__main__")
' "$@"
}
run_suite tools/test_pare_opt_x86.py --full -v
run_suite tools/test_pare_opt_vec.py -v
```

</details>

The hardening suite runs directly with the same environment and gate.

```bash
python3 tools/evis_slot.py --slots 2 -- /home/micah/envs/simd-bridge/bin/python3 -B tools/test_evis_engine_b_planners_hardening.py -v
```

## Changes

### Engine B

| # | Location in `tools/pare_opt_x86` | Failure and fix |
|---|---|---|
| 1 | `proofs.compiled`, `kernels.plugin` | Switching from `libevis.so` to the standalone plugin reused machine code from the first plugin. Both now key compiled code by resolved path, device, inode, size, modification and change times, and fold parameters. The disk proof key includes the resulting bytes. A regression test also replaces the legacy library at the same path. |
| 2 | `planner.plan_region` | A file-read handler could swallow a one-shot timeout. The shared `census.limited` timer repeats and reports a timeout for the affected kernel. |
| 3 | `planner.plan_region` | Some planner mistakes disappeared into refusal counts. Unexpected key, value and index errors now name the kernel, function and source line on stderr. Other candidates still get a turn. |
| 4 | `proofs.compiled` | Unsupported CRC widths, orders and polynomials could fail in the compiler and abort planning. They now produce a refusal before LLVM runs. |
| 5 | `proofs.instructions` | An invalid instruction could silently end the processor comparison early. Decoding now fails at the offending offset. |
| 6 | `proofs.proof_key` | The decoder determines the meaning of machine code. Its `iced-x86` version now joins the solver versions and prover digest in the proof key. |
| 7 | `planner.main` | Missing input directories previously produced a successful empty plan. The CLI validates input directories, output locations and a positive worker count before running proofs. |
| 8 | `proofs.JOBS` | An empty `PARE_BUILD_JOBS` value now uses the default worker count. |
| 9 | `kernels.plugin`, `planner.main` | The standalone planner defaults to the older plugin while its script exists. If the script is gone, the default uses `libevis.so`. An explicit request for the unavailable plugin gives a diagnostic. |

### Safe prefixes

| # | Location in `tools/pare_opt_vec` | Failure and fix |
|---|---|---|
| 10 | `proofs.covers`, `ranges_covered` | Unknown forms could count as proved. The checks now reject invalid types, widths, directions, step sizes and spans. A supplied comparison predicate must match the direction. The log checker also validates address ranges. |
| 11 | `proofs.main`, `from_log` | An unknown filter or an empty proof partition could report success without checking anything. Invalid or empty selections, missing logs and malformed log records now give exit code 2. An uncovered guard in a valid log gives exit code 1. |
| 12 | `build.py`, `bench_vec.py`, `sanitize.py` | The helpers assumed the old plugin, symbol names, messages, source filename and key file. They now handle both plugins. An external library without a key file is identified by its content. |
| 13 | `build.environment` | Inherited controls could steer other engines inside `libevis.so`. The child environment filters plugin controls while retaining gate and worker settings. |

### LLVM IR reader and audit

| # | Location in `tools/pare_alive2` | Failure and fix |
|---|---|---|
| 14 | `ll_text.Reader.next`, `Module._head` | Unsupported return types, incomplete atomics and unterminated metadata could spin at end of input. Lookahead can still report an empty token. Attempting to consume a missing token now raises `Unsupported`. |
| 15 | `ll_text.Reader.number`, `Module` | Missing numbers, malformed globals, empty memory effects and unterminated functions now follow the reader’s refusal path. An unsupported instruction is marked `?` so later instructions remain readable. |
| 16 | `train_audit.main`, `build` | The audit could delete existing results before discovering a missing old plugin or a failed new build. It validates inputs, rejects an old plugin under the output directory and checks the new file before cleanup. It also validates one-based partitions and the crate argument for refinement. |
| 17 | `pipeline.plugin`, `extract` | Extraction now falls back to `libevis.so` when `build.sh` is absent and isolates plugin controls. Eight IR cases compare the two plugins with metadata removed. |

## Evidence and limits

- The hardening suite traces one proof from each of six task families and checks the project files executed against the proof key. The shared solver cache keeps its own fingerprint. Other code paths may have additional dependencies.
- Additional checks exercise byte-set tables, changed contracts, deliberately invalid machine code, corrupted CLI plans and locks, token truncations and 1,500 deterministic IR mutations. The blind-split test invokes only the argument parser with benchmark dispatch blocked.
- The vector checks compare the output of native, vector, scalar-enabled and C calling convention builds of `micro.rs` under `libevis.so`. They also inject invalid IR and check that the plugin discards it.
- The edits change proof keys. Existing artifacts with the old keys need to be regenerated. The raw solver answers have separate keys. No runtime speedup was measured.
- The standalone vector plugin remains the default while `build_vec_prefix.sh` exists. Set `EVIS_USE_LIBEVIS=1` to select `libevis.so`. Removing the old plugin also requires updating the symbol and source expectations in `tools/test_pare_opt_vec.py`.
- No benchmark workloads, blind data, full training audit or repository-wide test run were used for this verification. The standalone vector sanitizer driver was not run against training crates.

## Open findings outside the permitted files

The command implementation is `tools/evis_cli/main.py` and the orchestration for safe prefixes is in `tools/evis_opt/seq.py`. The checkout has no `tools/evis_cli/cli.py`, `tools/pare_opt_x86/sanitize.py` or `tools/pare_opt_vec/planner.py`. The proposed patches below are retained from the earlier handoff and were not applied or counted in the verification above.

### `tools/evis_cli/main.py`

1. An unknown engine can fall back to plain rustc and still return success.
2. A missing Cargo executable can produce a traceback.
3. A damaged lock file can cause `--report` to fail after a successful build.

```diff
--- a/tools/evis_cli/main.py
+++ b/tools/evis_cli/main.py
@@ -145,6 +145,13 @@
     p.add_argument("--report", action="store_true", help="list what was changed")
     a, cargo = p.parse_known_args(argv)
     from evis_cli import driver
+    if a.engines:
+        os.environ["EVIS_ENGINES"] = a.engines
+    try:
+        driver.engines()  # only the wrapper would notice a name that does not exist, and then leave everything to plain rustc
+    except driver.Failed as e:
+        print(f"evis: {e}", file=sys.stderr)
+        return 2
     env = {**os.environ, "RUSTC_WRAPPER": str(driver.ROOT / "bin/evis")}
     env.update({k: v for k, v in (("EVIS_ENGINES", a.engines), ("EVIS_STRICT", "1" if a.strict else None), ("EVIS_NO_PROOF_CACHE", "1" if a.no_cache else None)) if v})
     script = driver.ROOT / "llvm-plugin/build_evis.sh"
@@ -168,13 +175,20 @@
     else:  # Either variable would hide the flags in the user's .cargo/config.toml. This is added to them. (`target.*.rustflags` hides it, though.)
         more = ["--config", "build.rustflags=" + driver.json.dumps(flags)]
     began = time.time()
-    r = subprocess.run([env.get("CARGO", "cargo"), "build", *more, *cargo], env=env)
+    try:
+        r = subprocess.run([env.get("CARGO", "cargo"), "build", *more, *cargo], env=env)
+    except OSError as e:
+        print(f"evis: cargo does not start: {e}", file=sys.stderr)
+        return 1
     if r.returncode == 0 and a.report:
         target = driver.Path(next(iter(driver.values(cargo, "--target-dir")), None) or env.get("CARGO_TARGET_DIR") or "target")
         locks = [f for f in sorted(target.rglob("*.evis-lock.json")) if f.stat().st_mtime >= began - 1]
         for f in locks:
-            lock = driver.json.loads(f.read_text())
-            print(f"{f.with_name(lock['file'])}: " + ", ".join(sorted(f"{x.get('kind')} in {x.get('function')}" for x in lock["applied"])))
+            try:
+                lock = driver.json.loads(f.read_text())
+                print(f"{f.with_name(lock['file'])}: " + ", ".join(sorted(f"{x.get('kind')} in {x.get('function')}" for x in lock["applied"])))
+            except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:  # the program is built all the same
+                print(f"evis: {f} cannot be read: {type(e).__name__}: {e}", file=sys.stderr)
         print(f"{len(locks)} file{'s' * (len(locks) != 1)} changed by evis")
     return r.returncode

```

### `tools/evis_opt/seq.py`

When a loop times out, the caller can cache an empty result until the inputs change. The proposed change leaves that build uncached if any of its loops timed out. The parser and varint planners use a similar pattern and would need separate verification.

```diff
--- a/tools/evis_opt/seq.py
+++ b/tools/evis_opt/seq.py
@@ -54,14 +54,17 @@
     if not names:
         return []

+    late = []  # a loop that ran out of time on a busy machine has not been refused
+
     def work(missing):
         from pare_opt_x86 import planner, proofs
         proofs.JOBS, left = workers, set(missing)
-        entries, evidence, _ = planner.make(ctx.contracts, where, workers=workers, only=lambda c: _context.slot_of(c) in left, **_context.knowing(planner.make, ctx))
+        entries, evidence, refused = planner.make(ctx.contracts, where, workers=workers, only=lambda c: _context.slot_of(c) in left, **_context.knowing(planner.make, ctx))
+        late.extend(k for k in refused if "not decided in" in k)
         return _context.by_loop(entries, evidence)

     from pare_opt_x86 import kernels as texts
-    entries, evidence = _context.together(_context.remembered("evis-opt-seq", lambda: _context.depends(ctx, where), names, work, cache_missing=True))
+    entries, evidence = _context.together(_context.remembered("evis-opt-seq", lambda: _context.depends(ctx, where), names, work, whole=lambda: not late, cache_missing=True))
     texts.write_plan(out / "seq.json", entries)
     (out / "seq.proofs.json").write_text(json.dumps(evidence))
     return adapters.from_x86(out / "seq.json", ctx.loops)
```

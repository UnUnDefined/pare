# One front end instead of two: `evis-rustc` and `evis-cc`

Date: 2026-12-25. Branch `feat/wc-single-frontend`, based on `7df8993`. Only `tools/evis_cli`, one function in `tools/pare_clang/driver.py`, a test file and this report.

## Verdict

**Built, on by default, and the same code comes out. `EVIS_SINGLE_FRONTEND=0` is the old way.**

| Compiling only, plans given or nothing to replace | Classic | Single | |
|---|---|---|---|
| Cargo build of 28 crates, 16 codegen units, `-j4`, median of 3 | 20.4 s | 14.2 s | **1.44x** |
| Cargo build of 28 crates, 1 codegen unit, `-j4`, median of 3 | 34.3 s | 25.4 s | **1.35x** |
| The part of it that plain rustc does not need, 16 units / 1 unit | 11.7 / 19.6 s | 5.5 / 10.7 s | |
| 144 C and C++ files of `train_cc`, planners switched off | 31.2 s | 26.3 s | **1.19x** |

| With planning, all proofs in the cache | Classic | Single | |
|---|---|---|---|
| Cargo build of 28 crates, 16 units, `-j2` (2 and 3 builds) | 69.8 s | 62.0 s | **1.13x** |
| The same 144 files, `EVIS_WORKERS=1` | 213.5 s | 192.8 s | **1.11x** |
| The same 144 files, `EVIS_WORKERS=2` | 211.2 s | 189.6 s | **1.11x** |

Read this before quoting the numbers:

- **In the first build of a program this is hardly felt.** Nothing is planned yet, and planning takes 6 to 9 minutes for these 28 crates (397 and 526 s classic, 472 s single). The table above is about every build
  after that. There too, most of the time is planning: compiling alone took 14 s, with `-j4`.
- **A crate without a plan gains nothing.** Rust: 0.00 to 0.08 s more, because the module is written down and the link is a process of its own. Before, such a crate was compiled once, too.
- **Fat and thin LTO go the classic way.** Reason and measurement below.
- The machine was shared with other agents at the time, at most 12 of its slots in use. The two ways ran in turns.
- The Cargo builds with given plans and the 40 single rustc commands were measured before the last change to the drivers. It only hides a variable from the planners (see "Tests"). All suites, all C and C++ files and
  the Cargo builds with planning ran again after it.

## Phase 1: where the time went

### Rust

`rustc` of each crate alone, seconds. "Survey" is pass 1 as evis runs it. In the classic way a crate with a plan costs one survey and one more full run with the plan.

| Crate | 1 unit: plain | survey | of plain: LLVM | types, borrows, metadata | 16 units: plain | survey |
|---|---|---|---|---|---|---|
| regex-automata | 7.16 | 9.57 | 5.11 | 1.62 | 3.00 | 3.46 |
| the program `wcprobe` | 7.03 | 7.64 | 6.32 | 0.02 | 2.03 | 2.29 |
| zune-jpeg | 1.49 | 1.56 | 0.66 | 0.78 | 1.25 | 1.15 |
| png | 1.17 | 3.09 | 0.63 | 0.40 | 0.80 | 2.40 |
| miniz_oxide | 0.68 | 0.90 | 0.47 | 0.19 | 0.54 | 0.66 |
| rustfft (no plan) | 0.60 | 0.55 | 0.08 | 0.44 | 0.62 | 0.63 |
| `wcprobe` with fat LTO | 15.25 | 27.17 | 13.18 | 0.02 | | |

- **How often is there a second pass?** 15 of the crates have a plan with 1 unit, 14 with 16 units, the program among them.
- **How much of a crate does a plan touch?** With 16 units, 54 of the 94 modules of those 14 crates have an entry, and 73 are compiled again. The other 19 are there because `EVIS_ANTI_SLP=auto` looks at functions that no
  entry names, or for the reason under "Labels". So leaving out what the plan does not touch saves a fifth. The rest of the gain is that a replay starts at OptimizerEarly, without the front end and without the first
  part of LLVM.
- **One module, the worst case, gains as well.** All of regex-automata with 1 unit, survey, link and pass 2: 14.6 to 10.7 s. aho-corasick 5.6 to 4.0 s, zune-jpeg 2.8 to 1.8 s.

### C and C++

All files of `train_cc`, flavour `wall`, sums in seconds, one at a time.

| Step | 137 C files | 7 C++ files |
|---|---|---|
| clang, the whole file | 5.48 | 4.32 |
| front end, IR as text | 2.18 | 2.53 |
| front end, IR as bitcode | 2.20 | |
| `opt`, drafts of guards | 5.41 | 2.29 |
| `opt`, second look at the late hook | | 2.26 |
| `opt`, both looks in one | | 2.14 |
| `clang -c` from the IR | 4.62 | 1.82 |
| `llc` | 2.17 | 0.57 |

Text or bitcode makes no difference in time (8.8 MB against 2.8 MB, written once). The waste was the front end, which ran twice, a second `opt` for every C++ file, and `fetch_headers.sh`, which compares all of
libLLVM for every file (60 ms). 11 of the 137 C files and 1 of the 7 C++ files get a draft.

## What was compared, and why this one

**Rust.** The rule was: the object of a second pass, byte for byte, or it is out.

| Way to spare the second pass | Result |
|---|---|
| `-C save-temps`, then `opt` and `llc` on the bitcode | Other code in 6 of 111, 5 of 26 and 2 of 6 functions |
| `-C incremental` | rustc cuts the crate into other units: 9 members become 43 |
| Exchange functions in the finished objects | Not what rustc would have made. Not tried further |
| **Write each module down at OptimizerEarly, let the same rustc go on from there** | **Same bytes for all of about 100 modules, with and without a plan** |

**C and C++.**

| Way | Result |
|---|---|
| Object from the output of `opt` | 143 of 144. In miniz `tdefl_flush_block` has 2414 bytes instead of 2366: `opt` belongs to rustc's fork of LLVM, which unrolls differently from clang 23.1.0 |
| Bitcode instead of text as input of `opt` | Other fingerprints in 5 of 137 C files and 1 of 7 C++ files, so other plans |
| **IR as text once, `clang -x ir` makes the object, `opt` works on the same text** | **Same code for all 144, 142 with the same bytes** |

The two files with other bytes differ in the number of a local label (`.Lstr.5` or `.Lstr.6`), in both flavours, and in nothing else.

## How it works

### `evis-rustc`

```
pass 1     the same command with -Zno-link. A plugin of its own writes each module down when it arrives at OptimizerEarly
link       rustc -Zlink-only: the file of plain rustc. In the background for a library, while the plan is made
replay     for each module that the plan can change: the same rustc with the same options compiles an empty crate, and at
           OptimizerEarly gets the module instead. From there on: same passes, same libevis.so, same plan, same code generator
link       once more, with the new objects in place of the old ones. Moved over, lock, audit: as before
```

`tools/evis_cli/checkpoint.py` drives this, `checkpoint.cpp` is the plugin (397 lines, built once by `g++` into `target/evis/checkpoint`, under a lock, its key in its name). No file in `llvm-plugin/` is changed. Bitcode alone is not enough
for the same bytes. The plugin also carries over:

- the order of uses, and which analyses LLVM had at hand for each function, since some passes only ask for what is known already
- the true attributes of intrinsics. LLVM's reader resets them, and then the fingerprint in a plan did not fit any more
- the counter for new names in the symbol table

**Labels.** The survey can use up numbers of that counter. If LLVM then takes one, a table for a `switch` is called `.11.rel` and not `.9.rel` as after a second pass. The code is the same, but the object has another
checksum. The plugin sees it happen, and that module is compiled again too.

**When the classic way is taken.** There is a list of options that are known to work. Anything else, and that is the default for options of the future, is compiled twice as before: LTO, bitcode in the objects, `-C incremental`,
`-Z` options, profiles, sanitizers, `--emit=asm` and so on. If a replay fails for any reason, evis says so in one line and runs a full second pass.

**Why not LTO.** After a link with fat LTO evis works at the vectorizer, in the middle of the function passes. The last place for a checkpoint of a module is the beginning of that link. Of 14.9 s of the program, 13.2 are after it. At
most a tenth could be saved.

**Cargo.** Libraries above a crate can start as soon as its metadata is there. The old way told Cargo when all of pass 1 was over, the new one passes the message on when it comes. Replays run side by side if Cargo's
jobserver has a token, and never wait for one.

### `evis-cc`

One run of the front end writes the IR, the dependency file and the warnings. The object for the case that nothing is replaced comes from that IR, by the same clang, next to the first `opt` if `EVIS_WORKERS` is not 1 and
there is a token. C++ files get one look instead of two if there is no draft. `opt` writes no text that nobody reads. With `EVIS_KEEP` all files are made as before.

clang still compiles the file as a whole if the code generator has something to say (`__attribute__((warning))`, `-Wframe-larger-than`), if `opt` or `clang -x ir` says anything at all, and with `-MJ`. **It also does so for
`cc -c file.c` with a relative name if the source uses `__FILE__` or `assert` without `-DNDEBUG`**: evis has always looked at the file under its full name, so there have to be two versions of the IR. Many Makefiles
are like that, and gain nothing.

## Is it the same?

| What | Compared | Result |
|---|---|---|
| Single rustc commands, plans given | 20 crates, 1 and 16 units: exit, messages, `.d`, objects, logs, locks, files in `EVIS_KEEP` | 40 of 40 the same |
| Cargo build, plans given | 29 libraries and the program, 1 and 16 units | Every object the same, program the same bytes |
| Cargo build with planning | The program, 16 units, 10 builds in three series | Same bytes and output in each series, 10 locks, audits empty |
| `evis-cc` with planning | 144 files, `EVIS_WORKERS` 1 and 2: code, `.d`, messages, plans, locks, files left | 288 of 288 the same, 18 files changed by evis, audits empty |
| `evis-cc`, planners switched off | 144 files in both flavours | 288 of 288 the same code |

Every entry of a plan is carried out by the same `libevis.so` under the same plan and key. `plan_hmac`, `FunctionFingerprint` and `moduleDigest` are untouched: raw IR is the text it was before, letter by letter.

**What is not the same: the metadata of a Rust library** (`lib.rmeta`, and with it the checksum of the `.rlib`). rustc hashes its options and the list of plugins into it, and there is one plugin more. No code
depends on it. Switching `EVIS_SINGLE_FRONTEND` makes Cargo build nothing anew, since Cargo does not know the variable. For a comparison take another target folder.

**What was not the same before either.** With several units an inline function is in several modules, and the first of them describes it. So `contracts`, `loop_profile.evisprof` and the reasons in
`evis_plan.proofs.json` vary from one classic build to the next. The plan did not, in 24 of 24 classic builds.

## Tests

`tools/test_evis_wc_single_frontend.py`: **40 tests, all pass**. Both ways side by side, through real `rustc`, Cargo and clang. The compilers are called through a script that counts, so a fast path that quietly became the slow one would
fail. In it: libraries, programs, test harnesses, `cdylib` and `staticlib` beside a library, native code inside a library, 1, 4 and 16 units, LTO, eight sets of options, three crates from the registry with all
engines, damaged checkpoints, errors in the program and in the link, planners that fail with and without `EVIS_STRICT=1`, dependency files in seven spellings, guards, both hooks, and that `TMPDIR` is empty.

Faults that the checks found before this was finished: a checksum that depended on numbers LLVM gives out anew in each process (it cost speed, not safety), the labels above, a linker that was stopped too early under
`EVIS_STRICT=1`, a message to Cargo that came twice when a link failed, and **a proof cache for each setting of the switch**. The last one: `_context.depends` puts every variable `EVIS_*` into the key of a kept answer, except
those on its list `NEUTRAL`. So `=0`, `=1` and no setting at all each had answers of their own, and whoever changed the switch planned everything again. My first "warm" comparison of the Cargo build was two cold ones for
that reason. The drivers now take the variable away while the planners work, and there is a test for it in Rust and in C.

The 23 existing suites that go through these files: 671 tests, **and none fails that does not fail on `7df8993` as well.** These 65 were red before:

| Suite | Fails, here and on the base |
|---|---|
| `cc_guard_gate` 1, `hint_unroll_pin` 2, `w1_followups` 2 | `build_evis.sh` does not build the version with ASan, see below |
| `hints_plugin` 41, `pixel_lto_hardening` 7, `wg_g1_integration` 6, `infra5` 3, `c5b_fixes` 2, `lto_survey` 1 | Not looked into |

## For the coordinator

1. **`build_evis.sh` does not build at `7df8993`.** `evis_seq_bitclosed.cpp` includes `evis_seq_bitclosed.h`, and group `SEQ` does not list it, so the script stops. That is five of the red tests above. I built `libevis.so` with a patched
   copy of the script and left the file alone.
2. **The next second is in `tools/evis_opt/_context.py::_names`.** It parses 137 planner sources with `ast` in every process. With its results kept on disk, `csparse_la.c` takes **0.45 s instead of 1.46** and
   `timsort_records.cpp` 0.92 instead of 1.84, same objects. For such files that is more than this branch saves. Tried from outside, nothing is built: the key was path, time, size, and a hash of which `.py` files
   exist, because those decide what a name means.
3. The text of `evis_plan.json` depends on whether an answer is new or from the cache: the keys of an entry come in another order. The content is the same, and so is the program.
4. **`NEUTRAL` in `tools/evis_opt/_context.py` is a trap for new variables.** Whoever adds an `EVIS_*` that changes no answer has to put it there, or hide it as I did. `EVIS_STRICT` and `EVIS_BACKEND` are not on the list
   today, so the first build with `EVIS_STRICT=1` plans everything again.
5. Dev-84 does not call `bin/evis`. It loads the plugin into rustc itself, so nothing here changes its numbers or its time.

## Limits

- The first build after an update waits for `g++`, about 5 s. Without a C++ compiler everything is compiled twice as before, and evis says so once.
- The plugin reads a private member of LLVM's symbol table and knows the passes of evis by the "Evis" in their names. Another LLVM version needs another look at `checkpoint.cpp`. The digest and the tests would show it.
- Val-Fresh v3 calls itself blind in its own source ("Only plain builds are allowed"), although my task called it open. I ran nothing of it. While looking for programs I had printed the list of its Rust dependencies and
  the first 95 lines of `val_fresh_v3.py`.

## Again

```
P=/home/micah/envs/simd-bridge/bin/python3
$P tools/evis_slot.py --slots 2 -- $P -B tools/test_evis_wc_single_frontend.py
EVIS_SINGLE_FRONTEND=0 bin/evis build --release      the classic way
```

# Wave D, Track 12: README visuals

2026-12-23, branch `feat/wd-visuals`, based on `be2e14e`. Not pushed. `README.md` is not touched.

One command turns a JSON file of measurements into five README pictures, each dark and light, and one offline HTML dashboard.

```bash
cd tools
python3 -m pare_visuals.render --input pare_visuals/sample_metrics.json --out-dir ../docs/assets/preview
```

It needs nothing but the Python standard library and takes a few seconds. No number is written in the drawing code.

| File | Size | Shows |
|---|---|---|
| `pare_hero_{dark,light}.svg` | 1100 x 420 | claim, five engraved stages from loop to kernel, three safety counts |
| `pare_speedups_{dark,light}.svg` | 1100 x 540 | time of Pare inside the time of rustc, two intervals per row, test loops apart, means of all splits |
| `pare_proof_wire_{dark,light}.svg` | 1100 x 480 | source lines wired to register lanes and instructions, with the proof certificate |
| `pare_soundness_{dark,light}.svg` | 1100 x 440 | explained share per split, four attacks on the proofs, one false claim that was stopped |
| `pare_layout_ci_{dark,light}.svg` | 1100 x 380 | every link order of 7 programs as a dot, the other 7 by name and mean |
| `showcase_dashboard.html` | 265 KB | the same data, with filters, lane inspector, theme switch and copy buttons |

## Embedding in the README

After the merge, render into `docs/assets/` (or keep `docs/assets/preview/`) and paste this. GitHub picks the file by the theme of the reader. The dashboard has a button that copies the same block, with a Markdown table.

```html
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/preview/pare_hero_dark.svg">
  <img alt="Pare: from a scalar loop to a proved kernel" src="docs/assets/preview/pare_hero_light.svg" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/preview/pare_speedups_dark.svg">
  <img alt="Time of Pare against rustc -O, per program and per split" src="docs/assets/preview/pare_speedups_light.svg" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/preview/pare_proof_wire_dark.svg">
  <img alt="Source lines wired to the proved instructions" src="docs/assets/preview/pare_proof_wire_light.svg" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/preview/pare_soundness_dark.svg">
  <img alt="Explained share per split and the checks of the proofs" src="docs/assets/preview/pare_soundness_light.svg" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/preview/pare_layout_ci_dark.svg">
  <img alt="Run times over random link orders" src="docs/assets/preview/pare_layout_ci_light.svg" width="100%">
</picture>
```

GitHub shows HTML files as source. To let readers use the dashboard, link to a GitHub Pages copy or tell them to open the file after a clone.

## Adding Wave C and D

`--input` takes several files. Later files go on top of earlier ones, and lists are merged by `id` or `name`. An overlay holds only what changed:

```json
{
  "meta": {"languages": ["Rust", "C"], "baseline": {"Rust": "rustc -O", "C": "clang -O3"}},
  "speedups": {
    "total": <programs measured>,
    "rows": [{"name": "...", "language": "C", "split": "C/Clang", "isa": "...", "what": "...",
              "base_ms": <n>, "pare_ms": <n>, "ratio": <new/old>, "interval": [<lo>, <hi>],
              "instructions": [<old>, <new>], "link_order": {"ratio": <n>, "interval": [<lo>, <hi>], "orders": <n>}}],
    "splits": [{"name": "Val-3", "workloads": <n>, "blind": true, "arms": [{"name": "safe default", "ratio": <n>}]}]
  },
  "coverage": {"splits": [{"name": "Val-3", "workloads": <n>, "blind": true, "firm": <%>, "explained": <%>, "fast": <%>, "pieces": <%>}]},
  "soundness": {"checks": [{"name": "poison and undef", "value": <n>, "note": "..."}]}
}
```

```bash
python3 -m pare_visuals.render --input pare_visuals/sample_metrics.json wave_d.json --out-dir ../docs/assets --kernel crc32
```

- Ratios are new time / old time. The pictures print the inverse as a speedup.
- `link_order` is optional. With it, a row counts as faster only if both intervals stay below 1.00. If only the first does, the row is pale and says "one build".
- `--kernel` picks the kernel of the wired diagram. `hex` and `crc32` are in the sample. A new one is one more entry in `kernels`.
- There is room for 8 splits, 3 arms per split, 12 program rows (9 if there are test loops), 6 checks, 15 source lines and 8 instructions. Extra programs are listed by name and number below the chart, and the slowest one always keeps its row. Too much of anything else is an error.
- The drawing code refuses to write a picture in which a label leaves the canvas or comes within 4 pixels of another label.

## Where the preview numbers come from

`sample_metrics.json` names a source for every block. The tests compare it with the files in this tree and with the Wave C reports on their branches.

| Numbers | Source |
|---|---|
| Program times, first interval, split means | `wave_b_wallclock.json`, `layer2b`, second quiet pass |
| Second interval (24 link orders) | Wave C Track 4, column "x86 only", on a busy machine |
| CRC test loops, layout dots | Wave C Track 1. The single times are from `target/s/layout_*.json` there, which are not in git. The tests check their means against the report |
| Explained shares | `wave_b_results.json`, `val2_wave_b.json` (mean only) |
| 93,906 damaged claims, 2,448 cross-checked, 150,000+ guard page calls, 4,624 crate tests | reports of the unified Layer 1, Wave B and Layer 2B |
| Queries, seconds, instructions of the kernels | proof file and `objdump` of the Track 1 binaries |

Val-2 programs are never named. Only their means are used.

## Where the brief and the sources disagree

The pictures follow the sources.

1. **Open soundness holes.** The brief asked for "0 poison holes". Research D4 confirmed three kinds on `be2e14e`: range without noundef, merged freezes, undef read twice. The picture shows a coral 3. It turns green once an overlay sets the value to 0.
2. **"Zero miscompilations"** reads "0 miscompilations in 84 workloads". That is what was tested.
3. **Solver times of 2.1 and 3.8 ms** are in no report. The certificate shows `unsat` and the recorded total (50 queries in 2 s for hex). A solver entry can carry `ms` when it gets measured.
4. **Rust and C.** Nothing on this base compiles C, so the preview says Rust. `meta.languages` changes that.
5. **64-byte alignment** is in no report and is left out.
6. **CRC-32 at 77x** is a test loop. Of the 53 programs only `fst_build` runs a CRC, mostly on less than 64 bytes, so it is drawn apart from the programs and says so.
7. **x86-model at 227K lines** is the figure of our notes. Counting the tracked files here gave about 245K. Pick one before publishing.

What does not flatter us stays visible: 41 of 53 programs do not change, blind code is at 1.00x (safe) and 0.99x (all), `serde_json_write`, `toml` and `ruzstd` gain in one build but other link orders do not confirm it, and `url_parse` is at 0.99x.

## Checks

`tools/test_pare_visuals.py` has 27 tests. It reads the finished files with its own parser, so a fault in the drawing code does not hide itself.

- Every SVG: strict XML, right `viewBox`, only ten allowed elements, no script, foreignObject, filter, style, link or outside address. Nothing off the canvas, no clipped label, no two labels touching, no line through a label. Eleven broken pictures show that the audit reports each fault.
- Merged file with invented Val-3, Val-4 and C/Clang numbers, in a temporary folder only: clean, and the new numbers appear.
- All numbers of the sample changed: none of the old ones is left in any picture.
- Dashboard: balanced markup, balanced script and style, nothing loaded, every id that the script uses exists.
- The committed previews are what the code draws now.

Two full runs in a row under `pare_slot.py`: 27 of 27 passed both times, none skipped (0.600s and 0.654s).

By hand, in Chrome on Windows: all five pictures viewed dark and light, and a scripted click through every control of the dashboard gave no script error, no outside request and a correct clipboard.

## Limits

- Text width is forced with `textLength`, so letters are spaced slightly differently depending on the monospace font of the reader. Bounds hold in any font.
- The dots of the engravings come from `sin` and `sqrt`, so another machine may place a few differently. Linux and Windows on this PC gave identical files. The preview test leaves the dots out.
- The dark colours of the brief are brighter than the usual lightness range for charts. Contrast and separation for colour-blind readers pass, except blue against green for tritanopia, where labels and textures carry the difference.

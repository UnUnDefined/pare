# Val-Fresh: candidates that did not get in

Track VF-1, 2026-12-24. The gate: a clean build with LLVM 23, the same result in every run, at least 50% of the instructions in the library's own code, at most 20% in the
allocator, 0.1 to 20 ms per run. Everything here was measured on plain `-O3` builds. evis saw none of these programs.

## Primaries that were replaced

| spec row | primary | replaced by | reason |
|---:|---|---|---|
| 9 | `minisat` 37dc6c6 | `cadical` 3.1.1 | does not compile with clang 23.1.0 |
| 11 | `pdqsort` b1ef26a | `ska_sort` 2c14d4b | own code 44.62%, 50% are needed |
| 18 | `sqlparser` 0.64.0 | `oxc_parser` 0.164.0 | own code 41.37%, 50% are needed. Allocator 28.28%, 20% are allowed |

**`minisat`.** Five errors in its headers, all in code that newer C++ does not allow:

- `minisat/utils/Options.h:285`, `:291`, `:293`: invalid suffix on literal; C++11 requires a space between literal and identifier
- `minisat/core/SolverTypes.h:55`: friend declaration specifying a default argument must be a definition
- `minisat/core/SolverTypes.h:63`: friend declaration specifying a default argument must be the only declaration

Patching upstream or turning errors off would not be a clean build. The spec names `cadical` in the same cell as `minisat`, so it came before the backup `glpk`, which was not
tried.

**`pdqsort`.** 21.4 M instructions, 100 000 records of 16 bytes in five orders. 55.38% of them are the comparison of two records. That is a lambda in the harness, inlined
into the loops of the library, and the harness is not what this split is about. `ska_sort` sorts the same records by the same key and gets 90.47%.

**`sqlparser`.** 56.7 M instructions for 160 analytical PostgreSQL statements: 41.37% own code, 39.36% system libraries (mostly malloc, free and memcpy), 18.62% functions of the
standard library. It fails both limits.

## Backups that were tried and are not used

An early version of the meter refused `petgraph` (own code 37.69%), and its backups were tried. The meter was wrong, see "The meter" in `val_fresh_curation_report.md`.
With the corrected one `petgraph` has 86.17% and is in the split, so these two are not needed:

| candidate | what came out |
|---|---|
| `graph` 0.3.2, backup of row 7 | cannot be measured this way. `page_rank` and `triangle_count` start threads of their own, and Callgrind's `--toggle-collect` sees only the thread that calls: 0.67 M instructions, nearly all of them for starting threads, and another number in every run (674 053, then 672 406) |
| `fixedbitset` 0.5.9, backup of row 8 | passes: own code 73.47%, allocator 6.74%, 1.3 ms |

## Not decided by these numbers

No candidate was dropped because of the blind-safe collision guard (section 1 of the spec). It was not run, see "Open" in the report.

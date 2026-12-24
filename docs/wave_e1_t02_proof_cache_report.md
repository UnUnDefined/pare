# Wave E.1, Track 2: shared proof and artifact cache

Branch `feat/e1-proof-cache`, based on `wave-d-complete`. Test corpora only. The Val-3 and Val-4 data and the sealed set were not opened. One slip: a search for method calls over all of `tools/` printed two source lines of `tools/pare_bench/val3_bench.py`. They are code of the harness, not data, and nothing here uses them.

## The short version

- **The cache works, but the 90% goal for the `Corpus` class is missed.** A warm run makes 1,064 solver calls instead of 7,571: 85.9% fewer. Counted by questions that reach a solver it is 87.9% fewer (631 instead of 5,215).
- **What may be kept is found again almost completely.** Of the questions that end in `sat` or `unsat`, 8 of 4,750 still reached a solver in the warm run (99.8% found). Everything else that is left is `unknown`, which this track may not keep.
- **Time drops less than calls.** The 19 tests took 351 s warm, 554 s cold and 590 s before. `unknown` answers were 57% of the solver time before, and they are nearly all of it now.
- **Discovery on 70 regions does reach the goal:** 20 calls instead of 530 (-96%), with the same rows word for word.
- **To get past 90% on `Corpus`,** `unknown` would have to be kept together with its step limit. That is a decision for you, see "Open points".

## What was built

| file | what it does |
|---|---|
| `tools/evis_cache/config.py` | on/off switches, directory, key file (32 random bytes, `0600`, made once), solver fingerprint |
| `tools/evis_cache/canon_smt2.py` | one way to write an SMT-LIB2 text |
| `tools/evis_cache/smt_cache.py` | Tier 1: what both solvers said about a text. SQLite in WAL mode, texts over 16 KiB as separate files |
| `tools/evis_cache/artifact_cache.py` | Tier 2: results of whole proofs, one signed JSON file each |
| `tools/pare_contract/solvers.py` | asks Tier 1 in `refute` and `Session.refute` |
| `tools/pare_contract/proof_cache.py` | one atomic file per entry, `shared` as a directory name, wider key |
| `tools/pare_bench/runtime_bench.py` | uses the shared contract cache unless `PARE_CONTRACT_CACHE` says otherwise |

### For Track 3 and the other engines

```python
from evis_cache import config, smt_cache, artifact_cache

fp = config.solver_fingerprint({"bitwuzla": {"some option": 1}})       # whatever changes how you ask
known = smt_cache.get_many(texts, "x86 dual", fp)                      # {index: ("unsat", "unsat")}
smt_cache.put_many([(text, bz, z3, bz_ms, z3_ms)], "x86 dual", fp)     # drops what must not be kept

artifact_cache.get("x86-ext", [name, kernel_sha256, prover_sha256, fp])
artifact_cache.put("x86-ext", [name, kernel_sha256, prover_sha256, fp], value)
```

- Use a `mode` of your own. `pare_contract` stores values with its `sat` entries and needs to find them there.
- `Printer` in `pare_x86_core/solver.py` numbers `t0, t1, ...` across queries. The cache never renames anything, so number each query from 0 or the same question will miss.
- `artifact_cache` believes the caller. Everything that has a say in the result must be in `key_obj`.
- `lookup_many` gives the costs too, and `put_many` takes an optional sixth value that comes back as `note`.

## What makes a hit safe

1. The key is the text, the mode and the exact solver builds. No code of ours is in it, so a refactor cannot make an entry wrong or lose it.
2. On every read: HMAC over all fields (constant time), then length, SHA-256 and BLAKE2b, then the stored text byte for byte. Anything wrong is a miss, is counted in `rejected`, and the next answer replaces it.
3. Only `("unsat", "unsat")` and `("sat", "sat")` are stored. `unknown`, timeouts, errors and disagreements are dropped.
4. If a question ever gets the opposite answer, both are deleted and it is reported. On this machine that is worth having.
5. `canonical_smt2` only turns comments and runs of blanks into one blank, and drops blanks inside parentheses. Texts that readers could understand differently (a carriage return in a comment, control characters, an open quote) are not cached at all.

`Session.refute` is bypassed under `STRICT_SMT`, with `EVIS_NO_PROOF_CACHE=1`, and in any process where a function of `solvers.py` was replaced. The last one matters for tests that listen to the solvers or plant a mistake: they get the real solvers, and nothing they do is kept.

Counted time (`CLOCK`) is charged on a hit as if the solvers had run, so budgets last as long as before.

## Where I did not follow the brief to the letter

- **The shared contract cache (Tier 2) is not on in every process.** `runtime_bench.py` turns it on, and `PARE_CONTRACT_CACHE=shared` does so anywhere else. Two reasons. The existing tamper test requires the cache to be off when the variable is unset. And `test_pare_independent_smt.py:101` plants an old solver bug and proves a false claim with it; with a default-on shared cache that false proof would be stored under the key of the correct code, for every worktree. Tier 1 is on by default, because it is keyed by the question and cannot be poisoned that way.
- **`pare-scan` counts by its source, not its binary.** The binary differs between worktrees, so hashing it would have stopped them from sharing anything. Where the scanner took part, its binary is already in the question.
- **`sat` costs one more question on a first run.** `pare_contract` never asked Z3 after a `sat`. Only agreements may be stored, so it is asked now, off the counted clock. It gets the values that Bitwuzla found and only has to see that they fit, which is quick. The values are stored with the entry.
- **`runtime_bench.py --fresh` also turns Tier 1 off.** Otherwise it would no longer be fresh.

## Measurements

### `Corpus` class of `test_pare_contract.py`

19 tests, one worker. "base" is the code before this branch.

| | base | empty cache | full cache | full against base |
|---|---|---|---|---|
| solver calls | 7,571 | 4,098 | 1,064 | **-85.9%** |
| questions | 5,215 | 5,404 | 5,373 | +3.0% |
| questions that reached a solver | 5,215 | 1,993 | 631 | **-87.9%** |
| calls for questions that ended in `sat` | 3,270 | 1,548 | 0 | -100% |
| calls for questions that ended in `unsat` | 3,270 | 1,478 | 30 | -99.1% |
| calls for questions that ended in `unknown` | 1,017 | 1,058 | 1,020 | +0.3% |
| seconds on `sat` | 4.0 | 4.8 | 0.9 | -77% |
| seconds on `unsat` | 222.7 | 193.6 | 5.8 | -97% |
| seconds on `unknown` | 304.7 | 344.0 | 332.5 | +9% |
| goals proved (`check` + `equal`) | 271 + 1,489 | 275 + 1,504 | 272 + 1,500 | |
| test time, all 19 | 590 s | 554 s | 351 s | -41% |

All 19 tests pass in all three runs. The cache takes 5.8 MB.

How to read the times: "base" ran as one process. The other two ran in three parts next to other jobs, so seconds are only good for the rough picture. Calls hardly depend on the load, because limits are counted in steps.

**There are more `unknown` answers with the cache: 555 before, 640 with an empty one, 623 with a full one.** The likely reason: `Session` keeps one Bitwuzla object that learns from every question. What the cache answers, it never sees, so some later questions close to their limit are no longer settled. The verdicts of the tests did not change and slightly more goals were proved, but it is a real side effect. It probably also explains the 3% more questions. The clearest case is `dot_i16`: 22 `unknown` questions without the cache, 29 with an empty one (measured before the last small change to how `sat` is confirmed).

### Discovery

70 regions from the test corpora, budget 3, one process each:

| | off | empty cache | full cache |
|---|---|---|---|
| solver calls | 530 | 384 | 20 (-96%) |
| seconds in solvers | 8.6 | 8.0 | 5.7 |
| CPU seconds in all | 11.2 | 10.8 | 8.0 |
| rows equal to "off", word for word | | 70 of 70 | 70 of 70 |

The 178 entries take 173 KiB.

### One lookup

| size of the question | miss | hit | store |
|---|---|---|---|
| 0.8 KB | 0.07 ms | 0.04 ms | 0.05 ms |
| 4.6 KB | 0.12 ms | 0.12 ms | 0.20 ms |
| 32 KB | 0.69 ms | 0.75 ms | 0.96 ms |

A small question to the solvers takes about 1 ms.

### `runtime_bench.prove`

Four small loops, two output directories as two worktrees: 0.40 CPU s in the first, 0.20 in the second, same rows. `--fresh` took 0.40 again and touched nothing shared.

## Tests

All through `pare_slot.py`, one worker each, on the final code.

| suite | result |
|---|---|
| `tools/test_evis_cache.py` (new) | 36 of 36, twice in a row |
| `tools/test_pare_canonical_cache.py` | 40 of 40 |
| `tools/test_pare_contract.py`, `Corpus` | 19 of 19 with an empty cache and with a full one |
| `tools/test_pare_contract.py`, all other classes, tamper test included | 147 of 147 |
| `tools/test_pare_independent_smt.py` | 15 of 15 |
| `tools/test_pare_float_laws.py -k test_wired` | passes |
| `tools/test_pare_mixers_varlen.py -k test_one_gate` | **fails, also on the code before this branch** and with the cache off |

- `test_pare_contract.py` ran in parts by class, not as one command. The three `Scanner` tests skip themselves without `target/release/pare-scan`, so it was built for them and removed again.
- `test_one_gate` expects a list of requirements from before Wave D added the "is initialized" ones. The test file is not mine to edit.
- `random_helpers` passes with 14 of 26 pairs proved and needs more than 13. It is 14 without this branch too, so that margin was thin before.
- The other test files that use `pare_contract` were not run.

Two bugs were found by the new tests and fixed: several processes opening a new database at once could get `database is locked` despite the timeout, and a third answer to a question that already had two different ones crashed `put_many`.

## Open points

- **`unknown` is what costs time now.** See above. The limits are counted in steps and not in seconds, so "no answer within this limit" would be repeatable, and it can never prove anything. `canonical_cache.py` already keeps such answers with their limit. Allowing it here, only for the same or a smaller limit, is the one change that would make warm runs much faster. It is against the rule for this track, so I left it out.
- **Warm runs can take another route.** The Bitwuzla object that a session keeps has not seen the questions that came from the cache, so a question close to its limit can come out differently. In a check of 55 corpus contracts all verdicts, goal counts and counted costs were the same, but over the whole `Corpus` class there were 12 to 15% more `unknown` answers. Use `EVIS_NO_PROOF_CACHE=1` to compare two runs step by step.
- **Nothing is ever deleted.** Delete `~/.cache/evis-proof-cache` to start over. Test runs with a key of their own leave rows that nobody else can read.
- **Other places that set a cache directory of their own** and were not mine to edit: `pare_opt_hints/bench_hints.py:110` and `pare_showcase/run_showcase.py:726`. Their `--fresh` now still gets Tier 1 answers unless they also set `EVIS_NO_PROOF_CACHE=1`. The same goes for `census.py` without `--cache`.

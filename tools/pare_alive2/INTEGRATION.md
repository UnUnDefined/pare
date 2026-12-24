# What to merge into the checker, and where

The plugin and `independent_smt.py` on this branch are complete by themselves. `hacks.py`, `verify.py` and `straight_blocks.cpp` were off
limits here, so these three patches wait for the merge. All apply to this branch with `git apply`.

Tried on a copy of this branch with all three patches and the plugin rebuilt: the tests of the gate, the schema, the plugin and discovery
(51 tests) and the 29 tests of `test_pare_soundness_wd.py` that use the plugin or the gate pass. The whole of `test_pare_contract.py` was
run on this branch, and not on the merged copy, so run it once after the merge.

## 1. `merge_gate.patch`: the gate asks `noundef_gate.judge` first (recommended)

Six lines in `hacks.gate`, right after the JSON was validated and before the proof cache is asked:

    ruling = noundef_gate.judge(region.contract, candidate.claim)
    if not ruling.ok:
        return ProofResult(False, "undef and poison: " + ..., region.id, region.digest, candidate)
    ...
    return dataclasses.replace(p, requires=(*p.requires, *(n.text for n in ruling.requires))) if p.proved and ruling.requires else p

It only reads the JSON, so it costs no solver time. The verdict does not go into the proof cache: it is made anew each time.
It refuses contracts whose freezes or ranges promise more than LLVM does, and any claim or contract that it cannot read. The plugin on this branch does not write such contracts
any more. Older plugins do, and so could a later change to the plugin.

What it does not do is find out whether a proof leans on `or disjoint` or on the index of an `insertelement`. That needs further
proofs. Whoever is about to change code because of a claim calls `noundef_gate.gate(region, candidate)` in place of `hacks.gate` and
gets both.

## 2. `merge_no_value.patch`: a second line of defence in `Region.no_value` (optional)

    elif "a" not in n and noundef_gate.promised(self.c, j) is False:
        gone[j] = b.const(1, 1)

With it `verify.py` itself gives a fresh symbol to every freeze of an argument, a load, a result of a call or a carried value that is
not `noundef`. The plugin on this branch marks those freezes in the contract already (see below), so nothing changes for its
contracts. It would matter for contracts that somebody else writes.

## 3. `merge_straight_blocks.patch`: pieces of straight code say more about their inputs (recommended)

`straight_blocks.cpp` leaves `range` and `noundef` out for every input that is not a load marked `!noundef`, because `writeRange` used to
promise too much. It does not any more, so the condition can go. Without the patch nothing is wrong: a missing `noundef` means no, and
`noundef_gate` then asks for "x is initialized" where that is certain.

## How a freeze says that it may be any value

`terms.py` gives a freeze a symbol of its own when its operand may have no value, and it finds that out from flags. A leaf has
no flags. So the plugin writes `freeze(x)` as

    {"op": "smax", "w": W, "a": [x, INT_MIN], "f": ["inbounds", "maybe_undef"]}
    {"op": "freeze", "w": W, "a": [that], "x": K}

`smax(x, INT_MIN)` is `x`. `inbounds` is a flag that no checker can discharge on an `smax`, so `terms._broken` takes it for broken, and
the freeze gets a fresh symbol. `x` is the number of the freeze: two freezes in the program are two nodes in the contract, however
similar they look. `maybe_undef` is there for readers (`noundef_gate`, `independent_smt.py`, people).

## New keys in the contract

| key | where | meaning |
|---|---|---|
| `noundef` | arguments, live-ins, loads, results of calls, carried values | never undef and never poison. Missing means no |
| `can_be_freed` | pointers with `dereferenceable` | the memory may be freed while the region runs, so it says nothing about later turns |

`range`, `nonnull` and `align` are written only next to `noundef: true`. A live-in pointer that is not null has `"range": ["1", "0"]`,
which wraps around: everything from 1 up. `schema.py` accepts all of this as it is.

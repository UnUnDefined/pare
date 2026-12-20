# ADR-0002 — Pare Loop IR v2 and certificate reuse

Proposed on 2026-12-20. The reference implementation lives in
[`pare_ir_v2.py`](../tools/pare_ir_v2.py) and
[`pare_discover_v2.py`](../tools/pare_discover_v2.py). It complements
[ADR-0001](adr-0001-pare-architecture.md). The existing scanner and certificate
store can migrate one family at a time.

## Decision

Use a typed loop as the portable unit of proof. A translated loop carries
its argument order, memory roles, domain, state transitions and outputs.
Function names, crate paths and source locations stay in a separate record
of the translation at each call site. Renaming a variable cannot invalidate
a reusable algebraic proof. Changing a slice from shared to mutable can.

Keep two paths through the compiler.

1. On a hit, validate and fingerprint the IR, resolve an audited record for
   this target and rehash the code. This path needs no SMT solver or e-graph.
2. On a miss, retain the original implementation or start offline discovery,
   validation and measurement. Admit a new record only after its checks pass.
   A missing certificate gives no authority to emit an unverified shortcut.

## Meaning of a loop

`LoopIR(scalar, params, body)` has one word type from `u8`, `u16`, `u32`, `u64`.
Each parameter has role `value` (invariant word), `slice` (shared) or `mut`
(exclusive). Slice loops iterate forward over a common length. Before the
first access or early return, the caller must establish equal lengths and
Rust's borrow guarantees. Translation validation must preserve any original
length check, its panic behavior and its position relative to writes.
Reject unsupported effects, aliasing, mixed widths and trapping arithmetic.

A word expression is a bound name, an in-range unsigned literal, or
`(op, left, right)`. Addition, subtraction and multiplication wrap modulo
`2^w`. Bitwise `and`, `or`, `xor` act on words. `shl` and logical `shr`
mask the count by `w-1`. `min` and `max` use unsigned order. `sat_add` and
`sat_sub` clamp to the representable range. `eq` and unsigned `uge` produce
a word equal to zero or one. Nested expressions cover combinations such as
`("min", ("sat_add", "acc", "x"), "cap")`.

| Body | Canonical payload | Observable behavior |
| --- | --- | --- |
| Map | `["map",dst,value]` | Read lane values and write the result to the current lane of `dst`. |
| Reduce | `["reduce",init,step]` | Return the final accumulator, or `init` on empty input. |
| Scan | `["scan",dst,init,step,inclusive]` | Compute the next accumulator from the old lane values. Store the new accumulator for inclusive scan or the old one for exclusive scan. |
| Recurrence | `["recurrence",count,[[init,step],...],result,indexed]` | Take `count` simultaneous state transitions and return `result` evaluated in the final state. |
| Search | `["search",predicate]` | Return the first index with a nonzero predicate or the common length as `usize`. |
| Pipeline | `["pipeline",[stage,...]]` | Perform at least two complete passes in order. Each sees the preceding writes. Only the last stage may return a scalar. |

In a slice step, a slice name reads its current element. Initializers and
trip counts read invariant words only. A recurrence uses scalar arguments
and one or more named states. Each step reads the same pre-transition state
and may also read an optional zero-based index. The index goes out of scope
before the final result. Pipeline stages share parameters. Each stage gets
its own local accumulator. Intermediate stages are maps or scans, and the
last stage may also reduce or search. Fusion needs a separate proof that
read/write order and observable outputs are preserved.

## Canonical bytes

Serialize `[2,scalar,[role,...],body]` as compact ASCII JSON with decimal
integers, lowercase booleans and no trailing newline. The Python encoder
uses arrays throughout, so object key order cannot affect the hash.
`fingerprint_ir` returns the lowercase hex SHA-256 of those exact bytes.
`from_json` round-trips through the encoder and rejects alternate encodings.
Change the version for any change to these bytes or their interpretation.

Bind parameters to `v0`, `v1`, … in ABI order. Continue numbering with the
accumulator or with recurrence states in declaration order followed by the
optional index. Each pipeline stage restarts local numbering after the
parameters. Resolve references through the lexical environment and reject
duplicates, shadowing and free variables. Numbering by first use would
wrongly merge `x-y` with `y-x` under the same two-argument ABI. Operand order,
constants and repeated uses are significant. Algebraic rewrites require
independent evidence.

The two interoperability fixtures in [the tests](../tools/test_pare_v2.py)
are the Fibonacci recurrence and in-place inclusive prefix sum.

```json
[2,"u32",["value"],["recurrence","v0",[[0,"v2"],[1,["add","v1","v2"]]],"v1",false]]
```

```json
[2,"u32",["mut"],["scan","v0",0,["add","v1","v0"],true]]
```

### Source admission

A signature and the presence of `wrapping_add` do not identify either loop.
A scalar increment repeated ten times returns 10, while Fibonacci returns 55.
Incrementing each element of `[1,2,4,8]` gives `[2,3,5,9]`, while a scan
gives `[1,3,7,15]`. Require the front end to resolve the initial state,
all transitions, the trip count, memory effects and the final projection
before selecting either certificate. The negative fixtures in the IR tests
must stay cache misses when porting the scanner to Rust.

## Discovery and proof boundaries

The discovery functions consume typed Pare expressions or open Z3 bit-vector
terms. Identify the operands explicitly. Other free words are invariant
parameters. The compiler must first validate the loop's bindings. Keep
an iteration index or a changing input out of the invariant set when
testing for constant matrix powering.

* `discover_absorber` tries invariant words and synthesizes a literal by
  counterexample refinement. It accepts `z` only when
  `step(z,x) != z` is unsatisfiable for arbitrary inputs and parameters.
  A parameter result names the invariant, such as `cap`. A left absorber
  permits a forward fold to stop at equality. A scan still owes its
  remaining stores.
* `discover_associativity` asks whether
  `f(f(a,b),c) != f(a,f(b,c))` has a model. Only an unsatisfiable query
  permits reassociation. Keep lane order unless commutativity is proved.
  Separately prove any identity used for padding and the carry transfer.
* `discover_affine_or_matrix_recurrence` takes an ordered mapping from
  state names to next-state expressions. It samples zero and unit vectors
  to propose the scalar slope and bias or two linear matrix columns.
  It then proves all rows of `F(s) = M*s + b` together over bit-vectors.
  For the two-state case the bias must be zero. Runtime coefficients may
  depend on invariant words. Matrix powering also needs a proof for
  iteration, including the zero-count identity and the final projection.

The only operator-specific solver code lowers primitive semantics. No
property is inferred from the operator spelling. A counterexample rejects
a proposed law. Solver `unknown` and exhausted synthesis budgets raise
`Inconclusive` and leave the original loop available. These are scalar
properties. Source translation, memory safety and machine code each need
their own validation.

## Rust port and cache contract

Use Rust enums for `Scalar`, `Role`, `Op` and the six body variants. Mirror
`Param`, `State`, `LoopIR` and the payload dataclasses with structs. A resolved
expression has variants `Lit(u64)`, `Var(Slot)` and
`Binary(Op, Box<Expr>, Box<Expr>)`. Preserve ordered arguments and states
in vectors. Intern equivalent subtrees in the optimizer while keeping the
wire encoding stable.

* Let `egglog` propose equivalent expressions. Recheck each accepted rewrite
  using a solver interface that distinguishes SAT, UNSAT and UNKNOWN.
  Z3 is the reference implementation. A future OxiZ adapter must pass the
  same formulas, negative controls and bit-width semantics.
* A backend receives validated IR, target, ABI and available features. It
  returns candidate bytes and proof obligations. Rattle x86-64 and a future
  Kraken ARM64 backend have separate certificate scopes. Neither backend
  can reuse the other's byte proofs.
* Bind the audited manifest to canonical IR, ABI, target, features, code
  digest, theorem statement, backend revision, checker digests and proof
  policy. For the Rattle path require both AnTT checkers, an empty axiom
  set and equality with the linked ELF symbol. Retain per-site translation
  evidence and repeat the final symbol check after linking.

`VerifiedIndex` stores immutable code for one `CertificateScope`. Its key
includes the manifest digest and IR fingerprint. `register` takes the two
expected digests from the trusted record and checks the supplied IR and
bytes. A conflicting entry fails. `lookup` validates the loop, checks the
binding and hashes the returned bytes again. A miss returns `None`.
The caller authenticates the manifest before registration. A digest supplied
alongside untrusted bytes cannot establish provenance. Existing textual
certificate keys need an audited mapping before migration to v2.

## Latency and reproduction

The target is less than 10 ms for a cached compile. Budget under 0.1 ms
for the fingerprint and under 1 ms for the complete in-memory lookup.
Both costs scale with the serialized IR size, and a hit also hashes the
code. The unit test measures repeated computation on a three-pass pipeline
with a 256-byte fixture. It excludes front-end extraction, process startup,
proof replay, Rust compilation and linking. Measure those stages separately
before claiming end-to-end compiler latency. Run the optional benchmark
on an available logical CPU. It prints per-family medians and p99 values
from 10,000 calls after 256 warmups for each operation.

```sh
python -B -m unittest -v tools/test_pare_v2.py
taskset -c 6 python -B tools/test_pare_v2.py --bench
```

## Linked x86-64 examples

The [scan and Fibonacci backend](../tools/pare_scan_rattle.py) associates the
two wire fixtures with explicit AnTT scalar specifications. Each fresh
build checks the corresponding Z3 property, runs the Rattle assembler,
extracts the linked symbol, and checks the implementation and byte bridge
with AnTT and both core kernels. Its verification record includes the IR,
byte digest, proof and statement hashes, target, features and checker pins.
The mapping of each fixture to its AnTT specification is a review boundary.

For a warm build, `compile_cached(node, index)` recognizes those exact
shapes by fingerprint and emits a Rust module with the certified bytes.
The scan requires an AVX2 scope and retains its runtime feature guard.
A miss returns `None`. The integration tests compare the emitted module
after alpha-renaming to the original linked build's source. Their timing
covers typed IR through module emission in memory. Rust source extraction,
translation validation, process startup, rustc and linking remain separate.

```sh
PARE_SCAN_CPU=4 python -B tools/test_pare_scan_rattle.py -v
```

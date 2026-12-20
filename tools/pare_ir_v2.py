"""Pare Loop IR v2. See docs/adr-0002-pare-v2-ir.md for the wire format.

No solver, compiler, filesystem, or source metadata on the lookup path.
All arithmetic expressions within one loop use the same unsigned word type.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
import json
from typing import TypeAlias


class Scalar(str, Enum):
    U8 = "u8"
    U16 = "u16"
    U32 = "u32"
    U64 = "u64"

    @property
    def bits(self) -> int:
        return int(self.value[1:])


class Role(str, Enum):
    MUT = "mut"      # &mut [T]
    SLICE = "slice"  # &[T]
    VALUE = "value"  # T


class Op(str, Enum):
    ADD = "add"
    SUB = "sub"
    MUL = "mul"
    AND = "and"
    OR = "or"
    XOR = "xor"
    SHL = "shl"
    SHR = "shr"
    MIN = "min"
    MAX = "max"
    SAT_ADD = "sat_add"
    SAT_SUB = "sat_sub"
    EQ = "eq"
    UGE = "uge"


# Rust: enum Expr { Lit(u64), Var(Slot), Binary(Op, Box<Expr>, Box<Expr>) }
Expr: TypeAlias = int | str | tuple[Op | str, "Expr", "Expr"]


@dataclass(frozen=True, slots=True)
class Param:
    name: str
    role: Role


@dataclass(frozen=True, slots=True)
class Map:
    dst: str
    value: Expr


@dataclass(frozen=True, slots=True)
class Reduce:
    acc: str
    init: Expr
    step: Expr


@dataclass(frozen=True, slots=True)
class Scan:
    dst: str
    acc: str
    init: Expr
    step: Expr
    inclusive: bool = True


@dataclass(frozen=True, slots=True)
class State:
    name: str
    init: Expr
    step: Expr


@dataclass(frozen=True, slots=True)
class Recurrence:
    count: Expr
    states: tuple[State, ...]
    result: Expr
    index: str | None = None  # Optional zero-based index, scoped to the steps.


@dataclass(frozen=True, slots=True)
class Search:
    predicate: Expr  # First nonzero lane, or slice length.


@dataclass(frozen=True, slots=True)
class Pipeline:
    stages: tuple[Map | Scan | Reduce | Search, ...]


@dataclass(frozen=True, slots=True)
class LoopIR:
    scalar: Scalar
    params: tuple[Param, ...]  # ABI order is significant.
    body: Map | Reduce | Scan | Recurrence | Search | Pipeline


def _bind(env: dict[str, str], name: str) -> None:
    if type(name) is not str or not name or "\0" in name or name in env:
        raise ValueError(f"invalid or shadowed binder {name!r}")
    env[name] = f"v{len(env)}"


def canonical_json(node: LoopIR) -> str:
    """Validate and number lexical binders by position, never by first use."""
    if type(node) is not LoopIR or type(node.params) is not tuple:
        raise ValueError("expected LoopIR with an ordered tuple of parameters")
    scalar = Scalar(node.scalar)
    limit = 1 << scalar.bits
    slots = {}
    roles = []
    values = {}
    mutable = set()
    for param in node.params:
        if type(param) is not Param:
            raise ValueError("expected a parameter")
        _bind(slots, param.name)
        role = Role(param.role)
        roles.append(role.value)
        if role is Role.VALUE:
            values[param.name] = slots[param.name]
        elif role is Role.MUT:
            mutable.add(param.name)

    def expr(e, scope):
        if type(e) is int and 0 <= e < limit:
            return e
        if type(e) is str and e in scope:
            return scope[e]
        if type(e) is tuple and len(e) == 3:
            op, a, b = e
            return [Op(op).value, expr(a, scope), expr(b, scope)]
        raise ValueError(f"invalid {scalar.value} expression or unbound variable {e!r}")

    def stage(s):
        if type(s) in (Map, Scan):
            if type(s.dst) is not str or s.dst not in mutable:
                raise ValueError("writes require a mutable slice")
            if type(s) is Map:
                return ["map", slots[s.dst], expr(s.value, slots)]
        if type(s) in (Reduce, Scan):
            local = slots.copy()
            _bind(local, s.acc)
            init = expr(s.init, values)
            step = expr(s.step, local)
            if type(s) is Reduce:
                return ["reduce", init, step]
            if type(s.inclusive) is not bool:
                raise ValueError("expected boolean scan mode")
            return ["scan", slots[s.dst], init, step, s.inclusive]
        if type(s) is Search:
            return ["search", expr(s.predicate, slots)]
        raise ValueError("expected a slice stage")

    body = node.body
    if type(body) is Recurrence:
        if len(values) != len(slots) or type(body.states) is not tuple or not body.states:
            raise ValueError("recurrences require scalar arguments and nonempty state")
        local = slots.copy()
        for state in body.states:
            if type(state) is not State:
                raise ValueError("expected a recurrence state")
            _bind(local, state.name)
        result = expr(body.result, local)
        if body.index is not None:
            _bind(local, body.index)
        states = [[expr(s.init, values), expr(s.step, local)] for s in body.states]
        kernel = ["recurrence", expr(body.count, values), states, result, body.index is not None]
    elif len(values) == len(slots):
        raise ValueError("slice loops need a slice to define their iteration domain")
    elif type(body) is Pipeline:
        stages = body.stages
        if type(stages) is not tuple or len(stages) < 2:
            raise ValueError("expected two or more ordered stages")
        if any(type(s) not in (Map, Scan) for s in stages[:-1]):
            raise ValueError("only the final stage can return a value")
        kernel = ["pipeline", [stage(s) for s in stages]]
    else:
        kernel = stage(body)
    return json.dumps([2, scalar.value, roles, kernel], separators=(",", ":"))


def fingerprint_ir(node: LoopIR) -> str:
    return sha256(canonical_json(node).encode("ascii")).hexdigest()


def from_json(data: str) -> LoopIR:
    """Read the canonical v2 bytes, rejecting any alternate encoding."""

    def expr(e):
        if isinstance(e, list):
            op, a, b = e
            return (Op(op), expr(a), expr(b))
        return e

    def stage(s):
        match s:
            case ["map", dst, value]:
                return Map(dst, expr(value))
            case ["reduce", init, step]:
                return Reduce(local, expr(init), expr(step))
            case ["scan", dst, init, step, inclusive]:
                return Scan(dst, local, expr(init), expr(step), inclusive)
            case ["search", pred]:
                return Search(expr(pred))
            case _:
                raise ValueError("bad slice stage")

    match json.loads(data):
        case [2, scalar, list() as roles, kernel]:
            params = tuple(Param(f"v{i}", Role(r)) for i, r in enumerate(roles))
        case _:
            raise ValueError("bad IR version or header")
    local = f"v{len(params)}"
    match kernel:
        case ["pipeline", list() as stages]:
            body = Pipeline(tuple(stage(s) for s in stages))
        case ["recurrence", count, list() as pairs, result, bool() as indexed]:
            if any(type(pair) is not list or len(pair) != 2 for pair in pairs):
                raise ValueError("bad state pair")
            states = tuple(
                State(f"v{i}", expr(init), expr(step))
                for i, (init, step) in enumerate(pairs, len(params))
            )
            index = f"v{len(params) + len(states)}" if indexed else None
            body = Recurrence(expr(count), states, expr(result), index)
        case _:
            body = stage(kernel)
    node = LoopIR(Scalar(scalar), params, body)
    if canonical_json(node) != data:
        raise ValueError("noncanonical IR")
    return node


@dataclass(frozen=True, slots=True)
class CertificateScope:
    """Namespace of an already audited store. See ADR-0002 for trust inputs."""

    backend: str
    target: str
    abi: str
    features: frozenset[str]
    manifest_sha256: str

    def __post_init__(self):
        if any(type(v) is not str or not v for v in (self.backend, self.target, self.abi)):
            raise ValueError("incomplete certificate scope")
        if type(self.features) is not frozenset or any(type(v) is not str for v in self.features):
            raise ValueError("features must be a frozenset of strings")
        digest = self.manifest_sha256
        if (
            type(digest) is not str
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError("expected an audited SHA-256 manifest digest")

    def key(self, node: LoopIR) -> tuple[CertificateScope, str]:
        return self, fingerprint_ir(node)


@dataclass(frozen=True, slots=True)
class _Entry:
    key: tuple[CertificateScope, str]
    code_sha256: str
    code: bytes

    def check(self, key):
        if key != self.key or sha256(self.code).hexdigest() != self.code_sha256:
            raise ValueError("certificate key or byte digest mismatch")


class VerifiedIndex:
    """In-memory index for records already accepted by the offline auditor.

    The caller supplies the trusted manifest scope and its IR/code digest pairs.
    This index checks integrity. It cannot authenticate an untrusted manifest.
    """

    def __init__(self, scope: CertificateScope):
        self.scope = scope
        self._entries = {}

    def register(
        self, node: LoopIR, code: bytes, *, expected_ir_sha256: str, expected_code_sha256: str
    ) -> None:
        if type(code) is not bytes or not code:
            raise ValueError("expected immutable nonempty code")
        key = self.scope.key(node)
        entry = _Entry((self.scope, expected_ir_sha256), expected_code_sha256, code)
        entry.check(key)
        if self._entries.setdefault(key, entry) != entry:
            raise ValueError("conflicting code for certificate key")

    def lookup(self, node: LoopIR) -> bytes | None:
        key = self.scope.key(node)
        entry = self._entries.get(key)
        if entry is None:
            return None
        entry.check(key)
        return entry.code

"""A value that is chosen by branches and depends on nothing but one small number is a table.

`BranchlessCodec` of tools/pare_contract finds such values in functions without loops and has a whole new contract proved. A compiler
pass needs less, and for loops too: this one value, at this place, is that entry of the table. So a copy of the contract gets one more
condition, `value == table[number]`, and `hacks.gate` has to prove that it is always true. Only values where branches meet are looked
at. LLVM turns sums, masks and selects into good code by itself, and a load would make them slower. The same goes for a choice between
two or three constants: on Train all such tables were of no use, and one made a program slower, because LLVM knew better what to do
with the branch. Hence CHOICES.
"""
import copy

from pare_contract import fingerprint, laws, schema
from pare_contract.isa_cover import ISACover, cuts

MOST_BYTES, MOST_NODES = 256, 3000
CHOICES = 3  # that a table has to replace


def width(w):
    """Bits of an entry in memory."""
    return next(b for b in (8, 16, 32, 64) if b >= w)


def candidates(contract, merges):
    """(node of the value, node of the number, the table) for the values in `merges`, the largest pieces first."""
    nodes, done = contract["body"]["nodes"], set()
    if not merges or len(nodes) > MOST_NODES:
        return
    sets, live = cuts(contract, 1, False), ISACover()._live(contract)
    for root in sorted(merges & live, reverse=True):
        if root in done or nodes[root]["w"] > 64:
            continue
        for s in sorted((s for s in sets[root] if len(s) == 1 and root not in s), key=sorted):
            leaf, = s
            n = nodes[leaf]["w"]
            inside = laws.cone(contract, root, s)
            if n > 8 or not inside or sum(nodes[i]["op"] == "ite" for i in inside) < CHOICES or width(nodes[root]["w"]) // 8 << n > MOST_BYTES:
                continue
            p = fingerprint.Program(contract, [root], given=[leaf])
            if len(p.atoms) == 1:
                done |= inside
                yield root, leaf, [v for v, in p.run([(i,) for i in range(1 << n)])]
                break


def stated(contract, root, leaf, table):
    """(copy of the contract with the condition `root == table[leaf]`, its node)"""
    c = copy.deepcopy(contract)
    nodes = c["body"]["nodes"]
    n, w = nodes[leaf]["w"], nodes[root]["w"]
    if len(table) != 1 << n or not all(type(v) is int and 0 <= v < 1 << w for v in table):
        raise ValueError("not a table for that")

    def put(op, w, *a, **more):
        nodes.append({"op": op, "w": w, **({"a": list(a)} if a else {}), **more})
        return len(nodes) - 1
    const = lambda w, v: put("const", w, v=str(v))  # noqa: E731
    rest = max(set(table), key=table.count)
    value, i = const(w, rest), 0
    while i < len(table):  # one range of numbers after the other
        j = i
        while j + 1 < len(table) and table[j + 1] == table[i]:
            j += 1
        if table[i] != rest:
            value = put("ite", w, put("ule", 1, put("sub", n, leaf, const(n, i)), const(n, j - i)), const(w, table[i]), value)
        i = j + 1
    return schema.validate(c), put("eq", 1, root, value)

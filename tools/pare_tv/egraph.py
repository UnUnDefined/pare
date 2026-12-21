"""Bounded, untrusted equality search over LLVM SSA expressions.

Use egglog's native Python binding to batch a whole query in one call.
Only constructors and small integers reach the parser. Extraction chooses
an existing SSA value, never code to splice into the module. The validator
replays the original definitions, including widths and GEP scales, in BV.
"""
from functools import lru_cache
from threading import local

from .llvm import require


_AC = ("Add", "Mul", "And", "Or", "Xor")
_BINARY = (*_AC, "Sub", "Shl", "Gep", "Eq", "Ne", "Ult", "Ule", "Ugt", "Uge")
_RULES = """
(datatype E (Id i64) (Lit i64) (Pow i64) (Addr E) (Select E E E)
            (Extend i64 E) (Low i64 E)
""" + " ".join(f"({op} E E)" for op in _BINARY) + """
)
(rewrite (Gep (Gep p a) b) (Gep p (Add a b)))
(rewrite (Gep p (Lit 0)) p)
(rewrite (Sub (Addr (Gep p b)) (Addr (Gep p a))) (Sub b a))
(rewrite (Sub (Addr (Gep p n)) (Addr p)) n)
(rewrite (Addr (Gep p a)) (Add (Addr p) a))
(rewrite (Sub (Add a b) (Add a c)) (Sub b c))
(rewrite (Add a (Sub b a)) b)
(rewrite (Sub (Add a b) a) b)
(rewrite (Sub (Add a b) b) a)
(rewrite (Sub (Sub a b) c) (Sub a (Add b c)))
(rewrite (Add (Sub a b) c) (Sub (Add a c) b))
(rewrite (Add x (Lit 0)) x)
(rewrite (Sub x (Lit 0)) x)
(rewrite (Mul x (Lit 1)) x)
(rewrite (Shl x (Lit 0)) x)
(rewrite (Mul x (Pow k)) (Shl x (Lit k)))
(rewrite (Select c x x) x)
(rewrite (Sub x x) (Lit 0))
(rewrite (Xor x x) (Lit 0))
(rewrite (Low w (Extend w x)) x)
(rewrite (Ugt y x) (Ult x y))
(rewrite (Uge y x) (Ule x y))
(rewrite (Ne y x) (Ne x y))
(rewrite (Eq y x) (Eq x y))
""" + "".join(f"""
(rewrite ({op} x y) ({op} y x))
(rewrite ({op} ({op} x y) z) ({op} x ({op} y z)))
""" for op in _AC) + "".join(f"""
(rewrite ({op} (Sub x y) (Lit 0)) ({op} x y))
(rewrite ({op} (Gep p x) (Gep p y)) ({op} x y))
(rewrite ({op} (Gep p x) p) ({op} x (Lit 0)))
""" for op in ("Eq", "Ne"))


_local = local()


@lru_cache(maxsize=1024)
def _match(program, count):
    # No cross-query equalities. Cache only alpha-numbered syntax and
    # the winning ordinal. Native bindings are thread-affine.
    from egglog import bindings
    if not hasattr(_local, "graph"):
        _local.graph = bindings.EGraph(num_threads=1)
        _local.graph.parse_and_run_program(_RULES)
    graph = _local.graph
    graph.parse_and_run_program("(push)")
    try:
        extracts = "".join(f"(extract $q{i})" for i in range(count + 1))
        results = graph.parse_and_run_program(program + "(run 4)" + extracts)
    finally:
        graph.parse_and_run_program("(pop)")
    goal, *choices = results[-count-1:]
    # Each extraction has its own term DAG. Numeric IDs are not portable.
    target = str(goal)
    return next((i for i, term in enumerate(choices) if str(term) == target), None)


class _Terms:
    def __init__(self):
        self.ids = {}
        self.code = []

    def term(self, x, depth=0):
        require(depth <= 24, "expression_depth")
        if isinstance(x, int):
            literal = f"(Lit {x - (1 << 64) if x >= 1 << 63 else x})"
            if x > 1 and x & (x - 1) == 0:
                self.code.append(f"(union {literal} (Pow {x.bit_length()-1}))")
            return literal
        if isinstance(x, tuple):
            op, *args = x
            require(op in _BINARY or op in ("Addr", "Select"), "expression_op")
            return "(" + op + " " + " ".join(self.term(a, depth+1) for a in args) + ")"
        if x in self.ids:
            return self.ids[x]
        require(len(self.ids) < 80, "expression_budget")
        i = len(self.ids)
        self.ids[x] = name = f"$v{i}"
        term = f"(Id {i})"
        if x.ty == "i64" and x.num is not None:
            term = self.term(x.num)
        elif x.op == "gep" and x.args[-1].ty == "i64" and x.scale == 1:
            term = self.term(("Gep", x.args[0], x.args[-1]), depth+1)
        elif x.op == "icmp" and x.args[0].ty in ("i64", "ptr") and not x.pred.startswith("s"):
            term = self.term((x.pred.title(), *x.args), depth+1)
        elif x.op == "ptrtoint" and x.ty == "i64":
            term = self.term(("Addr", x.args[0]), depth+1)
        elif x.op == "select" and x.ty == "i64":
            term = self.term(("Select", *x.args), depth+1)
        elif x.ty == "i64" and x.op.title() in (*_AC, "Sub", "Shl"):
            term = self.term((x.op.title(), *x.args), depth+1)
        elif x.op in ("trunc", "zext") and "i64" in (x.ty, x.args[0].ty):
            arg, = x.args
            if x.op == "zext" and x.ty == "i64":
                term = f"(Extend {int(arg.ty[1:])} {self.term(arg, depth+1)})"
            elif x.op == "trunc" and arg.ty == "i64":
                term = f"(Low {int(x.ty[1:])} {self.term(arg, depth+1)})"
        self.code.append(f"(let {name} {term})")
        return name


def propose(goal, choices):
    """Return a candidate, or None on a bounded miss. Proves nothing."""
    if not choices:
        return None
    terms = _Terms()
    queries = [f"(let $q{i} {terms.term(x)})" for i, x in enumerate([goal, *choices])]
    index = _match("".join(terms.code + queries), len(choices))
    return None if index is None else choices[index]

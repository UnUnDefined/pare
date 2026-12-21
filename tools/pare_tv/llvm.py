"""Read-only LLVM-C view of a verified module. Handles never outlive the context."""
from collections import defaultdict
from contextlib import contextmanager
import ctypes as ct
from functools import cache, cached_property
from pathlib import Path
import re
import subprocess


class Reject(Exception):
    """A failed obligation. Only successful checks may reach the plan writer."""


def require(ok, reason):
    if not ok:
        raise Reject(reason)


# LLVMOpcode from llvm-c/Core.h. All other operations remain opaque.
OPS = {
    9: "fadd", 11: "fsub", 13: "fmul", 16: "fdiv", 43: "fcmp", 51: "insertelement",
    1: "ret", 3: "switch", 39: "ptrtoint", 70: "br", 71: "br", 8: "add", 10: "sub", 12: "mul", 14: "udiv", 17: "urem",
    20: "shl", 21: "lshr", 22: "ashr", 23: "and", 24: "or", 25: "xor",
    27: "load", 28: "store", 29: "gep", 30: "trunc", 31: "zext",
    32: "sext", 41: "bitcast", 42: "icmp", 44: "phi", 45: "call",
    46: "select", 50: "extractelement", 52: "shufflevector", 53: "extractvalue", 54: "insertvalue",
}
PRED = "eq ne ugt uge ult ule sgt sge slt sle".split()
P, U, S = ct.c_void_p, ct.c_uint, ct.c_char_p


@cache
def library():
    root = Path(subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip())
    lib, = (root / "lib").glob("libLLVM.so.23*")
    llvm = ct.CDLL(str(lib))

    def bind(names, result=P, *args):
        for name in names.split():
            fn = getattr(llvm, "LLVM" + name)
            fn.argtypes, fn.restype = args, result
            setattr(llvm, name, fn)

    # LLVM defaults to truncating local names at 1024 bytes. Optimized
    # textual IR may have longer names differing only in the final digits.
    # Preserve them verbatim before creating any contexts or parsing SSA.
    bind("ParseCommandLineOptions", None, ct.c_int, ct.POINTER(S), S)
    llvm.ParseCommandLineOptions(2, (S * 2)(b"tv", b"--non-global-value-max-name-size=-1"), None)
    bind("ContextCreate")
    bind("DisposeMessage DisposeModule ContextDispose", None, P)
    bind("CreateMemoryBufferWithMemoryRangeCopy", P, S, ct.c_size_t, S)
    bind("ParseIRInContext", U, P, P, P, P)
    bind("VerifyModule", U, P, U, P)
    bind("GetTarget GetDataLayoutStr", S, P)
    bind("GetNamedFunction", P, P, S)
    bind("GetValueName2 GetAsString", P, P, P)
    bind("GetEnumAttributeKindForName", U, S, ct.c_size_t)
    bind("GetEnumAttributeAtIndex", P, P, U, U)
    bind("GetEnumAttributeValue", ct.c_uint64, P)
    bind("GetOperandBundleAtIndex GetOperandBundleArgAtIndex", P, P, U)
    bind("GetOperandBundleTag", P, P, ct.POINTER(ct.c_size_t))
    bind("GetNumOperandBundleArgs", U, P)
    bind("DisposeOperandBundle", None, P)
    bind("GetFirstParam GetNextParam GetFirstBasicBlock GetNextBasicBlock "
         "GetFirstInstruction GetNextInstruction GetFirstDbgRecord BasicBlockAsValue TypeOf "
         "PrintTypeToString GetGEPSourceElementType GetCalledValue "
         "IsAConstantInt IsAConstantPointerNull IsAConstantAggregateZero "
         "PrintValueToString GlobalGetValueType IsAGlobalVariable IsAFunction GetInitializer", P, P)
    bind("GetInstructionOpcode GetNumOperands GetNumSuccessors GetICmpPredicate "
         "GetNumIndices GetNumOperandBundles GetIntrinsicID IsGlobalConstant "
         "IsConstantString IsExternallyInitialized GetLinkage GetVolatile GetOrdering GEPGetNoWrapFlags", U, P)
    bind("GetFCmpPredicate GetFastMathFlags", U, P)
    bind("IsAConstantFP", P, P)
    bind("GetTypeContext", P, P)
    bind("IntTypeInContext", P, P, U)
    bind("ConstBitCast", P, P, P)
    bind("GetNumMaskElements", U, P)
    bind("GetMaskValue", ct.c_int, P, U)
    bind("GetIndices", ct.POINTER(U), P)
    bind("ConstIntGetZExtValue", ct.c_uint64, P)
    bind("GetOperand GetIncomingBlock GetSuccessor GetSwitchCaseValue GetAggregateElement", P, P, U)
    _verify_opcodes(llvm)
    return llvm


def module(raw):
    return _module(library(), raw)


@contextmanager
def _module(api, raw):
    ctx, mod, err = api.ContextCreate(), P(), P()
    try:
        buf = api.CreateMemoryBufferWithMemoryRangeCopy(raw, len(raw), b"input")
        require(not api.ParseIRInContext(ctx, buf, ct.byref(mod), ct.byref(err)), "invalid_ir")
        require(not api.VerifyModule(mod, 2, ct.byref(err)), "invalid_ssa")
        target = api.GetTarget(mod)
        layout = api.GetDataLayoutStr(mod)
        require(not target or target == b"x86_64-unknown-linux-gnu", "target")
        require(not layout or (layout.startswith(b"e-") and
                not re.search(rb"(?:^|-)p0?:(?!64:64(?:-|$))", layout)), "data_layout")
        yield mod
    finally:
        if err:
            api.DisposeMessage(err)
        if mod:
            api.DisposeModule(mod)
        api.ContextDispose(ctx)


def walk(first, advance):
    while first:
        yield first
        first = advance(first)


# Independent of both lookup tables. Exercise LLVM 23's two branch
# instructions separately and compare by position, including their numbers.
_PROBE_PREDS = "eq ne ugt uge ult ule sgt sge slt sle".split()
_PROBE = b"""
define i32 @probe(ptr %p, i32 %x, float %f, <2 x i32> %v) {
entry:
  %a = add i32 %x, 1
  %b = sub i32 %x, 1
  %c = mul i32 %x, 3
  %d = udiv i32 %x, 3
  %e = urem i32 %x, 3
  %g = shl i32 %x, 2
  %h = lshr i32 %x, 2
  %i = ashr i32 %x, 2
  %j = and i32 %x, 3
  %k = or i32 %x, 3
  %l = xor i32 %x, 3
  %m = load i32, ptr %p
  store i32 %x, ptr %p
  %q = getelementptr i32, ptr %p, i32 1
  %r = trunc i32 %x to i8
  %s = zext i8 %r to i32
  %t = sext i8 %r to i32
  %u = ptrtoint ptr %p to i64
  %w = bitcast float %f to i32
  %fa = fadd float %f, %f
  %fs = fsub float %f, %f
  %fm = fmul float %f, %f
  %fd = fdiv float %f, %f
  %fc = fcmp oeq float %f, %f
  %vec = insertelement <2 x i32> %v, i32 %x, i32 0
  %elt = extractelement <2 x i32> %v, i32 0
  %shuf = shufflevector <2 x i32> %v, <2 x i32> %v, <2 x i32> zeroinitializer
  %pair = insertvalue { i32, i32 } poison, i32 %x, 0
  %field = extractvalue { i32, i32 } %pair, 0
  %val = call i32 @probe(ptr %p, i32 %x, float %f, <2 x i32> %v)
  %sel = select i1 %fc, i32 %x, i32 %val
""" + b"".join(f"  %{p} = icmp {p} i32 %x, 0\n".encode() for p in _PROBE_PREDS) + b"""
  br i1 %eq, label %left, label %right
left:
  br label %end
right:
  switch i32 %x, label %end [ ]
end:
  %out = phi i32 [ %x, %left ], [ %sel, %right ]
  ret i32 %out
}
"""


def _verify_opcodes(api=None):
    """Run once via cached library(), or explicitly to retest the tables."""
    api = api or library()
    expected = ("add sub mul udiv urem shl lshr ashr and or xor load store gep trunc zext sext "
                "ptrtoint bitcast fadd fsub fmul fdiv fcmp insertelement extractelement "
                "shufflevector insertvalue extractvalue call select").split()
    expected += ["icmp"] * len(_PROBE_PREDS) + ["br", "br", "switch", "phi", "ret"]
    with _module(api, _PROBE) as mod:
        fn = api.GetNamedFunction(mod, b"probe")
        codes, preds = [], []
        for bb in walk(api.GetFirstBasicBlock(fn), api.GetNextBasicBlock):
            for inst in walk(api.GetFirstInstruction(bb), api.GetNextInstruction):
                codes.append(api.GetInstructionOpcode(inst))
                if expected[len(codes)-1] == "icmp":
                    preds.append(api.GetICmpPredicate(inst))
        if (len(codes) != len(expected) or codes[-5:-3] != [71, 70]
                or dict(zip(codes, expected)) != OPS or [OPS.get(c) for c in codes] != expected):
            raise RuntimeError(f"LLVM 23 opcode self-test failed: {list(zip(codes, expected))}")
        if PRED != _PROBE_PREDS or preds != list(range(32, 42)):
            raise RuntimeError(f"LLVM 23 predicate self-test failed: {preds}, {PRED}")


def name(v):
    size = ct.c_size_t()
    ptr = library().GetValueName2(v, ct.byref(size))
    return ct.string_at(ptr, size.value).decode()


def printed(ref):
    api = library()
    ptr = api.PrintValueToString(ref)
    try:
        return ct.string_at(ptr).decode()
    finally:
        api.DisposeMessage(ptr)


class Value:
    """Use LLVM value identity throughout, including unnamed local slots."""
    def __init__(self, fn, ref, op="constant", local=None, bb=None):
        self.fn, self.ref, self.op, self.local, self.bb = fn, ref, op, local, bb
        self.noalias = False
        self.dereferenceable = 0

    @cached_property
    def has_debug_records(self):
        return bool(library().GetFirstDbgRecord(self.ref))

    @cached_property
    def ty(self):
        return self.fn.type_name(library().TypeOf(self.ref))

    @cached_property
    def num(self):
        api = library()
        if api.IsAConstantInt(self.ref):
            if int(self.ty[1:]) <= 64:
                return api.ConstIntGetZExtValue(self.ref)
            if self.ty in ("i128", "i256"):
                ptr = api.PrintValueToString(self.ref)
                try:
                    return int(ct.string_at(ptr).split()[1]) % (1 << int(self.ty[1:]))
                finally:
                    api.DisposeMessage(ptr)
        return None

    @cached_property
    def null(self):
        return self.ty == "ptr" and bool(library().IsAConstantPointerNull(self.ref))

    @cached_property
    def fp_bits(self):
        # Going through a host double quiets some signaling NaNs.
        api = library()
        if self.ty in ("float", "double") and api.IsAConstantFP(self.ref):
            ctx = api.GetTypeContext(api.TypeOf(self.ref))
            ty = api.IntTypeInContext(ctx, 32 if self.ty == "float" else 64)
            val = api.ConstBitCast(self.ref, ty)
            require(api.IsAConstantInt(val), "fp_constant")
            return api.ConstIntGetZExtValue(val)
        return None

    @cached_property
    def fast_math(self):
        require(self.op in ("fadd", "fmul", "call"), "fp_flags")
        return library().GetFastMathFlags(self.ref)

    def token(self):
        if self.fp_bits is not None:
            ty = "f32" if self.ty == "float" else "f64"
            return f"const:{ty}:{self.fp_bits}"
        if self.null:
            return "const:ptr:null"
        if self.num is not None:
            return f"const:{self.ty}:{self.num}"
        require(self.local is not None and self.ty != "void", "unbound_value")
        return self.local

    @cached_property
    def args(self):
        a = library()
        return [self.fn.value(a.GetOperand(self.ref, i))
                for i in range(a.GetNumOperands(self.ref))]

    @cached_property
    def incoming(self):
        return dict(zip(self.sources, self.args))

    @cached_property
    def sources(self):
        # Switches can have several edges to the same PHI. Keep operand
        # indices intact for the escape walk (LLVM verifies equal values).
        return [self.fn.labels[library().GetIncomingBlock(self.ref, i)]
                for i in range(len(self.args))]

    @cached_property
    def cases(self):
        # LLVM 23 stores case values separately, indexed by successor.
        api = library()
        return [self.fn.value(api.GetSwitchCaseValue(self.ref, i))
                for i in range(1, api.GetNumSuccessors(self.ref))]

    @cached_property
    def ordered(self):
        # LLVMGEPFlagInBounds and LLVMGEPFlagNUW, respectively.
        inbounds, nuw = 1, 4
        mask = inbounds | nuw
        return self.op == "gep" and library().GEPGetNoWrapFlags(self.ref) & mask == mask

    @cached_property
    def mask(self):
        a = library()
        return [a.GetMaskValue(self.ref, i) for i in range(a.GetNumMaskElements(self.ref))]

    def vector_constant(self, lanes):
        require(self.op == "constant", "vector_input")
        result = []
        for j in range(lanes):
            ref = library().GetAggregateElement(self.ref, j)
            require(ref and self.fn.value(ref).num is not None, "vector_constant")
            result.append(self.fn.value(ref).num)
        return result

    @cached_property
    def pred(self):
        if self.op == "fcmp":
            return ("false oeq ogt oge olt ole one ord uno ueq ugt uge ult ule une true"
                    .split()[library().GetFCmpPredicate(self.ref)])
        return PRED[library().GetICmpPredicate(self.ref) - 32]

    @cached_property
    def dereferenceable_bundles(self):
        """Exact pointer and byte-count operands of genuine llvm.assume calls."""
        api = library()
        if self.op != "call" or not api.GetNumOperandBundles(self.ref):
            return ()
        callee = api.GetCalledValue(self.ref)
        if not (api.IsAFunction(callee) and api.GetIntrinsicID(callee)
                and name(callee) == "llvm.assume"):
            return ()
        pairs = []
        for i in range(api.GetNumOperandBundles(self.ref)):
            bundle = api.GetOperandBundleAtIndex(self.ref, i)
            try:
                size = ct.c_size_t()
                tag = api.GetOperandBundleTag(bundle, ct.byref(size))
                if (ct.string_at(tag, size.value) == b"dereferenceable"
                        and api.GetNumOperandBundleArgs(bundle) == 2):
                    ptr, count = (self.fn.value(api.GetOperandBundleArgAtIndex(bundle, j))
                                  for j in range(2))
                    if ptr.ty == "ptr" and count.ty == "i64":
                        pairs.append((ptr, count))
            finally:
                api.DisposeOperandBundle(bundle)
        return tuple(pairs)

    @cached_property
    def intrinsic(self):
        a = library()
        callee = a.GetCalledValue(self.ref)
        require(a.IsAFunction(callee) and a.GetIntrinsicID(callee)
                and not a.GetNumOperandBundles(self.ref), "untrusted_call")
        return name(callee)

    @cached_property
    def index(self):
        a = library()
        require(a.GetNumIndices(self.ref) == 1, "aggregate_index")
        return a.GetIndices(self.ref)[0]

    def memory_check(self):
        api = library()
        require(not api.GetVolatile(self.ref) and not api.GetOrdering(self.ref),
                "volatile_or_atomic")

    @cached_property
    def scale(self):
        ty = self.fn.type_name(library().GetGEPSourceElementType(self.ref))
        if len(self.args) == 3:
            require(re.fullmatch(r"\[\d+ x i8\]", ty) and self.args[1].num == 0, "array_gep")
            return 1
        require(len(self.args) == 2, "gep_indices")
        scale = {"float": 4, "double": 8, "i8": 1, "i16": 2, "i32": 4, "i64": 8, "[1 x i8]": 1,
                 "[2 x i8]": 2, "[4 x i8]": 4, "[8 x i8]": 8, "<16 x i8>": 16,
                 "<8 x i8>": 8, "<4 x i8>": 4}.get(ty)
        require(scale, "gep_type")
        return scale

    @cached_property
    def table(self):
        a = library()
        require(a.IsAGlobalVariable(self.ref) and a.IsGlobalConstant(self.ref)
                and not a.IsExternallyInitialized(self.ref)
                and a.GetLinkage(self.ref) in (8, 9), "nonlocal_or_mutable_table")
        init = a.GetInitializer(self.ref)
        ty = self.fn.type_name(a.GlobalGetValueType(self.ref))
        match = re.fullmatch(r"\[(\d+) x i8\]", ty)
        require(match and init, "table_initializer")
        length = int(match[1])
        require(0 < length <= 65536, "table_length")
        if a.IsAConstantAggregateZero(init):
            return bytes(length)
        require(a.IsConstantString(init), "table_initializer")
        size = ct.c_size_t()
        data = a.GetAsString(init, ct.byref(size))
        require(size.value == length, "table_length")
        return ct.string_at(data, length)


class Function:
    def __init__(self, mod, symbol):
        api = library()
        require(re.fullmatch(r"[-A-Za-z0-9_$._]+", symbol), "symbol")
        f = api.GetNamedFunction(mod, symbol.encode())
        require(f and api.GetFirstBasicBlock(f), "missing_function")
        self.ref = f
        self.symbol = symbol
        self.types, self.values, self.labels = {}, {}, {}
        self.blocks, self.succ, self.pred = {}, {}, defaultdict(list)
        self.users = defaultdict(list)
        self.params = []
        self.slot = 0
        noalias = api.GetEnumAttributeKindForName(b"noalias", 7)
        deref = api.GetEnumAttributeKindForName(b"dereferenceable", 15)
        for i, p in enumerate(walk(api.GetFirstParam(f), api.GetNextParam), 1):
            v = Value(self, p, "param", "%" + self.identifier(p))
            v.noalias = bool(api.GetEnumAttributeAtIndex(f, i, noalias))
            attr = api.GetEnumAttributeAtIndex(f, i, deref)
            if attr:
                v.dereferenceable = api.GetEnumAttributeValue(attr)
            self.params.append(v)
            self.values[p] = v
        for b in walk(api.GetFirstBasicBlock(f), api.GetNextBasicBlock):
            label = self.identifier(api.BasicBlockAsValue(b))
            self.labels[b] = label
            body = self.blocks[label] = []
            for r in walk(api.GetFirstInstruction(b), api.GetNextInstruction):
                code = api.GetInstructionOpcode(r)
                v = Value(self, r, OPS.get(code, f"opcode_{code}"), bb=label)
                if v.ty != "void":
                    v.local = "%" + self.identifier(r)
                self.values[r] = v
                body.append(v)
        self.entry = next(iter(self.blocks))
        for b, body in self.blocks.items():
            term = body[-1].ref
            edges = [self.labels[api.GetSuccessor(term, j)]
                     for j in range(api.GetNumSuccessors(term))]
            self.succ[b] = edges
            for dst in edges:
                self.pred[dst].append(b)
            # Visit every operand, even on instructions outside the candidate.
            for inst in body:
                for j in range(api.GetNumOperands(inst.ref)):
                    arg = self.values.get(api.GetOperand(inst.ref, j))
                    if arg is not None:
                        self.users[arg].append((inst, j))

    def identifier(self, ref):
        s = name(ref)
        if not s:
            self.slot += 1
            return str(self.slot - 1)
        require(not s.isdigit() and re.fullmatch(r"[-A-Za-z0-9_$._]+", s), "local_name")
        return s

    def value(self, ref):
        if ref not in self.values:
            self.values[ref] = Value(self, ref)
        return self.values[ref]

    def type_name(self, ty):
        if ty not in self.types:
            a = library()
            ptr = a.PrintTypeToString(ty)
            self.types[ty] = ct.string_at(ptr).decode()
            a.DisposeMessage(ptr)
        return self.types[ty]

    def reachable(self, skip=None):
        live, stack = set(), [self.entry]
        while stack:
            b = stack.pop()
            if b != skip and b not in live:
                live.add(b)
                stack.extend(self.succ[b])
        return live

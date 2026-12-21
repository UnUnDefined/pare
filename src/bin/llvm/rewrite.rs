//! Mutate a verified module in memory. A plan authorizes the semantics of a
//! region. LLVM checks the resulting SSA, types, dominance and PHI coverage.
use super::{
    api::{Api, Handle, Module},
    builders,
    plan::{int_width, Argument, Binding, Bindings, Operand, Pair, Site},
    Result,
};
use std::{
    collections::{HashMap, HashSet},
    ffi::{c_char, CStr, CString},
};

// Resolve the extra C builders from precisely the loaded LLVM DSO. A
// process can have several libLLVM versions, each with its own contexts.
unsafe fn fp_builder(api: &Api, name: &CStr) -> Result<Handle> {
    #[repr(C)]
    struct DlInfo {
        file: *const c_char,
        base: Handle,
        symbol: *const c_char,
        address: Handle,
    }
    unsafe extern "C" {
        fn dladdr(address: Handle, info: *mut DlInfo) -> i32;
        fn dlopen(file: *const c_char, flags: i32) -> Handle;
        fn dlsym(lib: Handle, name: *const c_char) -> Handle;
        fn dlclose(lib: Handle) -> i32;
    }
    let mut info = std::mem::MaybeUninit::uninit();
    if dladdr(api.LLVMTypeOf as Handle, info.as_mut_ptr()) == 0 {
        return Err("cannot locate loaded LLVM".into());
    }
    const RTLD_NOW_NOLOAD: i32 = 2 | 4; // Linux
    let lib = dlopen(info.assume_init().file, RTLD_NOW_NOLOAD);
    if lib.is_null() {
        return Err("cannot reopen loaded LLVM".into());
    }
    let ptr = dlsym(lib, name.as_ptr());
    // The original Api still owns its reference for the entire rewrite.
    dlclose(lib);
    if ptr.is_null() {
        return Err(format!("missing LLVM symbol {name:?}").into());
    }
    Ok(ptr)
}

#[derive(Default)]
struct Locals {
    values: HashMap<String, Handle>,
    blocks: HashMap<String, Handle>,
    params: HashSet<Handle>,
    next: usize,
}

// LLVM numbers unnamed arguments, blocks and non-void instructions in a
// single sequence. Preserve those slots when rebuilding header PHIs.
impl Locals {
    unsafe fn record(&mut self, a: &Api, v: Handle, block: Option<Handle>) -> Result<()> {
        let mut len = 0;
        let bytes = (a.LLVMGetValueName2)(v, &mut len);
        let name = if len == 0 {
            self.next += 1;
            (self.next - 1).to_string()
        } else {
            std::str::from_utf8(std::slice::from_raw_parts(bytes.cast(), len))?.to_owned()
        };
        let previous = if let Some(bb) = block {
            self.blocks.insert(name, bb)
        } else {
            self.values.insert(format!("%{name}"), v)
        };
        if previous.is_some() {
            return Err("ambiguous LLVM local name".into());
        }
        Ok(())
    }
    unsafe fn collect(m: &Module, f: Handle) -> Result<Self> {
        let mut l = Self::default();
        let a = m.api;
        let mut arg = (a.LLVMGetFirstParam)(f);
        while !arg.is_null() {
            l.record(a, arg, None)?;
            l.params.insert(arg);
            arg = (a.LLVMGetNextParam)(arg);
        }
        let mut bb = (a.LLVMGetFirstBasicBlock)(f);
        while !bb.is_null() {
            l.record(a, (a.LLVMBasicBlockAsValue)(bb), Some(bb))?;
            let mut inst = (a.LLVMGetFirstInstruction)(bb);
            while !inst.is_null() {
                if (a.LLVMTypeOf)(inst) != (a.LLVMVoidTypeInContext)(m.ctx) {
                    l.record(a, inst, None)?;
                }
                inst = (a.LLVMGetNextInstruction)(inst);
            }
            bb = (a.LLVMGetNextBasicBlock)(bb);
        }
        Ok(l)
    }
    fn value(&self, key: &str) -> Result<Handle> {
        self.values
            .get(key)
            .copied()
            .ok_or_else(|| format!("unknown SSA value {key}").into())
    }
    fn block(&self, key: &str) -> Result<Handle> {
        self.blocks
            .get(key)
            .copied()
            .ok_or_else(|| format!("unknown block {key}").into())
    }
}

struct Emitter<'a> {
    m: &'a Module<'a>,
    extra: &'a builders::Api,
    b: Handle,
    locals: Locals,
    id: usize,
}

#[derive(Default)]
struct Symbols {
    leaves: HashMap<String, Handle>,
    tables: HashMap<Vec<u8>, Handle>,
}

impl Emitter<'_> {
    fn name(&self, prefix: &str) -> CString {
        CString::new(format!("pare.{prefix}.{}", self.id)).unwrap()
    }

    unsafe fn abi_type(&self, ty: &str) -> Result<Handle> {
        let a = self.m.api;
        let ctx = self.m.ctx;
        Ok(match ty {
            "()" => (a.LLVMVoidTypeInContext)(ctx),
            "f32" => (a.LLVMFloatTypeInContext)(ctx),
            "f64" => (self.extra.LLVMDoubleTypeInContext)(ctx),
            "ptr" => (a.LLVMPointerTypeInContext)(ctx, 0),
            p if p.starts_with("*const ") || p.starts_with("*mut ") => {
                (a.LLVMPointerTypeInContext)(ctx, 0)
            }
            _ => (a.LLVMIntTypeInContext)(
                ctx,
                int_width(ty).ok_or_else(|| format!("unsupported cert type {ty}"))?,
            ),
        })
    }

    unsafe fn operand(&self, operand: Operand, expected: Handle) -> Result<Handle> {
        let a = self.m.api;
        let v = match operand {
            Operand::Local(key) => self.locals.value(key)?,
            Operand::Null => (self.extra.LLVMConstNull)(self.abi_type("ptr")?),
            Operand::Float { width, bits } => {
                let ty = self.abi_type(if width == 32 { "f32" } else { "f64" })?;
                let int = (a.LLVMConstInt)((a.LLVMIntTypeInContext)(self.m.ctx, width), bits, 0);
                let cast: unsafe extern "C" fn(Handle, Handle) -> Handle =
                    std::mem::transmute(fp_builder(a, c"LLVMConstBitCast")?);
                cast(int, ty)
            }
            Operand::Int { width, bits } => {
                (a.LLVMConstInt)((a.LLVMIntTypeInContext)(self.m.ctx, width), bits, 0)
            }
        };
        if (a.LLVMTypeOf)(v) != expected {
            return Err(match operand {
                Operand::Local(key) => format!("wrong type for {key}").into(),
                _ => "wrong type for constant".into(),
            });
        }
        Ok(v)
    }

    unsafe fn table(&self, symbols: &mut Symbols, bytes: Vec<u8>) -> Result<Handle> {
        if let Some(&global) = symbols.tables.get(&bytes) {
            return Ok(global);
        }
        let x = self.extra;
        let name = CString::new(format!(".pare.lut.{}", symbols.tables.len()))?;
        // Explicit length and DontNullTerminate preserve embedded zeros and the exact array size.
        let init = (x.LLVMConstStringInContext2)(self.m.ctx, bytes.as_ptr().cast(), bytes.len(), 1);
        let array = (x.LLVMArrayType2)(self.abi_type("i8")?, bytes.len() as u64);
        let global = (x.LLVMAddGlobal)(self.m.raw, array, name.as_ptr());
        (x.LLVMSetInitializer)(global, init);
        (x.LLVMSetGlobalConstant)(global, 1);
        (x.LLVMSetLinkage)(global, 9); // LLVMPrivateLinkage
        (x.LLVMSetUnnamedAddress)(global, 2); // LLVMGlobalUnnamedAddr
        (x.LLVMSetAlignment)(global, 16);
        symbols.tables.insert(bytes, global);
        Ok(global)
    }

    // Use wrapping arithmetic. A range with either a truncated size or
    // a wrapped end address must never satisfy the fast-path guard.
    unsafe fn disjoint(&self, pair: &Pair) -> Result<Handle> {
        let (a, x, b) = (self.m.api, self.extra, self.b);
        let ptr = self.abi_type("ptr")?;
        let i64_ty = self.abi_type("i64")?;
        let len = self.operand(Operand::Local(pair.len), i64_ty)?;
        let constant = |n| (a.LLVMConstInt)(i64_ty, n, 0);
        let cmp =
            |pred, lhs, rhs, label| (a.LLVMBuildICmp)(b, pred, lhs, rhs, self.name(label).as_ptr());
        let and = |lhs, rhs| (x.LLVMBuildAnd)(b, lhs, rhs, self.name("and").as_ptr());
        let bytes = (x.LLVMBuildMul)(
            b,
            len,
            constant(pair.elem_bytes),
            self.name("bytes").as_ptr(),
        );
        let size_ok = cmp(37, len, constant(u64::MAX / pair.elem_bytes), "size.ok"); // ule
        let range = |key| -> Result<_> {
            let p = self.operand(Operand::Local(key), ptr)?;
            let start = (x.LLVMBuildPtrToInt)(b, p, i64_ty, self.name("start").as_ptr());
            let end = (x.LLVMBuildAdd)(b, start, bytes, self.name("end").as_ptr());
            Ok((start, end, cmp(35, end, start, "nowrap"))) // uge
        };
        let (a0, a1, a_ok) = range(pair.a_ptr)?;
        let (b0, b1, b_ok) = range(pair.b_ptr)?;
        let disjoint = (x.LLVMBuildOr)(
            b,
            cmp(37, a1, b0, "before"),
            cmp(37, b1, a0, "before"),
            self.name("disjoint").as_ptr(),
        );
        let ok = and(and(size_ok, and(a_ok, b_ok)), disjoint);
        // A short input may bypass every use of a pointer in the scalar
        // loop. Poison in a speculative check must not defeat a false guard.
        Ok((x.LLVMBuildFreeze)(b, ok, self.name("pair.ok").as_ptr()))
    }
}

unsafe fn successors(a: &Api, term: Handle) -> Vec<Handle> {
    (0..(a.LLVMGetNumSuccessors)(term))
        .map(|i| (a.LLVMGetSuccessor)(term, i))
        .collect()
}

// Require a cyclic region with the declared boundaries. Reject e.g. an early return,
// an unwind out of the loop, or an edge back into the preheader.
unsafe fn region(
    a: &Api,
    x: &builders::Api,
    pre: Handle,
    head: Handle,
    exits: &[Handle],
) -> Result<HashSet<Handle>> {
    let mut seen = HashSet::new();
    let mut work = vec![head];
    let mut edges = HashMap::new();
    while let Some(bb) = work.pop() {
        if exits.contains(&bb) || !seen.insert(bb) {
            continue;
        }
        let term = (a.LLVMGetBasicBlockTerminator)(bb);
        if bb == pre
            || ((a.LLVMIsABranchInst)(term).is_null() && (x.LLVMIsASwitchInst)(term).is_null())
        {
            return Err("unexpected loop exit or non-branch in region".into());
        }
        let next = successors(a, term);
        work.extend(&next);
        edges.insert(bb, next);
    }
    if exits
        .iter()
        .any(|bb| *bb == pre || *bb == head || !edges.values().any(|next| next.contains(bb)))
    {
        return Err("invalid loop exit".into());
    }
    // An exit cannot actually be a loop block. Outer loops may return
    // through the preheader, which starts a new traversal of this site.
    let mut outside = HashSet::new();
    work.extend_from_slice(exits);
    while let Some(bb) = work.pop() {
        if bb == pre || !outside.insert(bb) {
            continue;
        }
        if seen.contains(&bb) {
            return Err("exit re-enters loop".into());
        }
        work.extend(successors(a, (a.LLVMGetBasicBlockTerminator)(bb)));
    }
    let mut live: HashSet<_> = exits.iter().copied().collect();
    loop {
        let before = live.len();
        for (bb, next) in &edges {
            if next.iter().any(|n| live.contains(n)) {
                live.insert(*bb);
            }
        }
        if live.len() == before {
            break;
        }
    }
    if live.len() != seen.len() + exits.len() {
        return Err("unreachable exit".into());
    }
    let blocks = seen.clone();
    // Peel the DAG backwards. Any remaining node reaches a cycle.
    loop {
        let before = seen.len();
        let remove: Vec<_> = seen
            .iter()
            .filter(|b| !edges[b].iter().any(|n| seen.contains(n)))
            .copied()
            .collect();
        for b in remove {
            seen.remove(&b);
        }
        if before == seen.len() {
            break;
        }
    }
    if seen.is_empty() {
        return Err("no loop on this edge".into());
    }
    Ok(blocks)
}

// LLVM-C has no setter for an incoming block. Rebuild the leading PHIs
// when splitting a conditional edge, preserving even self-references.
unsafe fn split_phis(a: &Api, b: Handle, header: Handle, pre: Handle, guard: Handle) {
    let mut phi = (a.LLVMGetFirstInstruction)(header);
    while !(a.LLVMIsAPHINode)(phi).is_null() {
        let next = (a.LLVMGetNextInstruction)(phi);
        (a.LLVMPositionBuilderBefore)(b, phi);
        let mut n = 0;
        let name = (a.LLVMGetValueName2)(phi, &mut n);
        let name = if n == 0 {
            CString::default()
        } else {
            CString::new(std::slice::from_raw_parts(name.cast::<u8>(), n)).unwrap()
        };
        let new = (a.LLVMBuildPhi)(b, (a.LLVMTypeOf)(phi), c"".as_ptr());
        for i in 0..(a.LLVMCountIncoming)(phi) {
            let mut from = (a.LLVMGetIncomingBlock)(phi, i);
            if from == pre {
                from = guard
            }
            (a.LLVMAddIncoming)(new, &mut (a.LLVMGetIncomingValue)(phi, i), &mut from, 1);
        }
        (a.LLVMReplaceAllUsesWith)(phi, new);
        (a.LLVMInstructionEraseFromParent)(phi);
        (a.LLVMSetValueName2)(new, name.as_ptr(), n);
        phi = next;
    }
}

// Exclude paths from the entry that bypass the exit, including the other
// arm of a split fast path. A PHI operand is used on its predecessor edge.
unsafe fn dominated(a: &Api, entry: Handle, exit: Handle) -> HashSet<Handle> {
    if !(a.LLVMIsAReturnInst)((a.LLVMGetBasicBlockTerminator)(exit)).is_null() {
        return HashSet::from([exit]);
    }
    let reachable = |start, stop| {
        let mut seen = HashSet::new();
        let mut work = vec![start];
        while let Some(bb) = work.pop() {
            if bb != stop && seen.insert(bb) {
                work.extend(successors(a, (a.LLVMGetBasicBlockTerminator)(bb)));
            }
        }
        seen
    };
    let bypass = reachable(entry, exit);
    let mut blocks = reachable(exit, std::ptr::null_mut());
    blocks.retain(|bb| !bypass.contains(bb));
    blocks
}

struct FastPath {
    function: Handle,
    block: Handle,
    region: HashSet<Handle>,
    found: Option<Handle>,
    not_found: Option<Handle>,
    result: Handle,
    ptr_offset: Handle,
    end_offset: Handle,
    base: Option<Handle>,
}

impl Emitter<'_> {
    unsafe fn merge(&self, path: &FastPath, exit: Handle, mut old: Handle) -> Result<Handle> {
        let (a, b) = (self.m.api, self.b);
        let entry = (a.LLVMGetFirstBasicBlock)(path.function);
        let blocks = dominated(a, entry, exit);
        let mut uses = vec![];
        let mut preds = vec![];
        let mut bb = entry;
        while !bb.is_null() {
            if bb != path.block && !path.region.contains(&bb) {
                let mut inst = (a.LLVMGetFirstInstruction)(bb);
                while !inst.is_null() {
                    let phi = !(a.LLVMIsAPHINode)(inst).is_null();
                    if phi || blocks.contains(&bb) {
                        for i in 0..(a.LLVMGetNumOperands)(inst) as u32 {
                            if (a.LLVMGetOperand)(inst, i) == old
                                && (!phi || blocks.contains(&(a.LLVMGetIncomingBlock)(inst, i)))
                            {
                                uses.push((inst, i));
                            }
                        }
                    }
                    inst = (a.LLVMGetNextInstruction)(inst);
                }
            }
            if bb != path.block {
                for next in successors(a, (a.LLVMGetBasicBlockTerminator)(bb)) {
                    if next == exit {
                        preds.push(bb);
                    }
                }
            }
            bb = (a.LLVMGetNextBasicBlock)(bb);
        }
        if uses.is_empty() {
            return Err("no dominated exit uses for merge".into());
        }
        (a.LLVMPositionBuilderBefore)(b, (a.LLVMGetFirstInstruction)(exit));
        let merged = (a.LLVMBuildPhi)(b, (a.LLVMTypeOf)(old), self.name("merge").as_ptr());
        for mut from in preds {
            (a.LLVMAddIncoming)(merged, &mut old, &mut from, 1);
        }
        for (inst, index) in uses {
            (a.LLVMSetOperand)(inst, index, merged);
        }
        Ok(merged)
    }

    unsafe fn bind_exit(&self, path: &FastPath, exit: Handle, bindings: &Bindings) -> Result<()> {
        let (a, b) = (self.m.api, self.b);
        let mut required = HashSet::new();
        let mut inst = (a.LLVMGetFirstInstruction)(exit);
        while !(a.LLVMIsAPHINode)(inst).is_null() {
            required.insert(inst);
            inst = (a.LLVMGetNextInstruction)(inst);
        }
        for (&dest, &src) in bindings {
            let old = self.locals.value(dest)?;
            let ty = (a.LLVMTypeOf)(old);
            let mut value = match src {
                Binding::Value(v) => self.operand(v, ty)?,
                Binding::Result => path.result,
                Binding::Found => path.found.ok_or("missing $found comparison")?,
                Binding::NotFound => path.not_found.ok_or("missing $not_found comparison")?,
                Binding::ResultPtr | Binding::EndPtr => {
                    let mut offset = if src == Binding::EndPtr {
                        path.end_offset
                    } else {
                        path.ptr_offset
                    };
                    if (a.LLVMTypeOf)(offset) != self.abi_type("i64")? {
                        return Err("expected i64 byte offset".into());
                    }
                    (a.LLVMPositionBuilderBefore)(b, (a.LLVMGetBasicBlockTerminator)(path.block));
                    (self.extra.LLVMBuildInBoundsGEP2)(
                        b,
                        self.abi_type("i8")?,
                        path.base.ok_or("missing base_ptr")?,
                        &mut offset,
                        1,
                        self.name("ptr").as_ptr(),
                    )
                }
            };
            if ty != (a.LLVMTypeOf)(value) {
                return Err(format!("invalid exit binding type {dest}").into());
            }
            let phi = if required.remove(&old) {
                old
            } else if !self.locals.params.contains(&old)
                && path.region.contains(&(a.LLVMGetInstructionParent)(old))
            {
                self.merge(path, exit, old)?
            } else {
                return Err(format!("invalid exit binding {dest}").into());
            };
            let mut fast = path.block;
            (a.LLVMAddIncoming)(phi, &mut value, &mut fast, 1);
        }
        if !required.is_empty() {
            return Err("missing exit PHI binding".into());
        }
        Ok(())
    }
}

unsafe fn rewrite(
    m: &Module,
    extra: &builders::Api,
    b: Handle,
    symbols: &mut Symbols,
    site: Site,
    id: usize,
) -> Result<()> {
    let a = m.api;
    let f = (a.LLVMGetNamedFunction)(m.raw, CString::new(site.function)?.as_ptr());
    if f.is_null() {
        return Err(format!("missing function {}", site.function).into());
    }
    let emit = Emitter {
        m,
        extra,
        b,
        locals: Locals::collect(m, f)?,
        id,
    };
    let locals = &emit.locals;
    let abi_type = |ty| emit.abi_type(ty);
    let pre = locals.block(site.preheader)?;
    let header = locals.block(site.header)?;
    let exit = locals.block(site.exit)?;
    let branch = (a.LLVMGetBasicBlockTerminator)(pre);
    if (a.LLVMIsABranchInst)(branch).is_null() || exit == pre {
        return Err("expected loop preheader branch".into());
    }
    let next = successors(a, branch);
    let [edge] = next
        .iter()
        .enumerate()
        .filter_map(|(i, v)| (*v == header).then_some(i))
        .collect::<Vec<_>>()[..]
    else {
        return Err("expected a unique preheader to header edge".into());
    };
    let early = site
        .early
        .as_ref()
        .map(|(bb, _)| locals.block(bb))
        .transpose()?;
    if early == Some(exit) {
        return Err("identical split exits".into());
    }
    let mut exits = vec![exit];
    exits.extend(early);
    let region = region(a, extra, pre, header, &exits)?;
    let base = site
        .base_ptr
        .map(|s| emit.operand(Operand::Local(s), abi_type("ptr")?))
        .transpose()?;
    let mut types = site
        .inputs
        .iter()
        .map(|ty| abi_type(ty))
        .collect::<Result<Vec<_>>>()?;
    let needs_found = early.is_some() || site.uses(Binding::Found);
    let needs_not_found = site.uses(Binding::NotFound);
    let paired_pointers =
        !site.legacy && site.uses(Binding::ResultPtr) && site.uses(Binding::EndPtr);
    let mut args = site
        .args
        .into_iter()
        .zip(&types)
        .map(|(arg, &ty)| match arg {
            Argument::Value(v) => emit.operand(v, ty),
            Argument::Bytes(bytes) => emit.table(symbols, bytes),
        })
        .collect::<Result<Vec<_>>>()?;
    let ret = abi_type(site.output)?;
    let len_ty = types[site.length];
    if len_ty == abi_type("u32")? && site.threshold.max(site.stride) > u32::MAX as u64 {
        return Err("threshold or stride overflow".into());
    }
    let post_add = site
        .post_add
        .map(|s| {
            if !matches!(site.output, "f32" | "f64") {
                int_width(site.output).ok_or("post_add requires numeric result")?;
            }
            emit.operand(s, ret)
        })
        .transpose()?;
    let ty = (a.LLVMFunctionType)(ret, types.as_mut_ptr(), types.len() as u32, 0);
    let leaf = if let Some(&leaf) = symbols.leaves.get(&site.symbol) {
        leaf
    } else {
        let name = CString::new(site.symbol.as_str())?;
        if !(a.LLVMGetNamedFunction)(m.raw, name.as_ptr()).is_null() {
            return Err("pre-existing leaf".into());
        }
        let leaf = (a.LLVMAddFunction)(m.raw, name.as_ptr(), ty);
        if (a.LLVMGetNamedFunction)(m.raw, name.as_ptr()) != leaf {
            return Err("leaf name collision".into());
        }
        (a.LLVMSetVisibility)(leaf, 1); // hidden, direct call
        let kind = (a.LLVMGetEnumAttributeKindForName)(c"nounwind".as_ptr(), 8);
        (a.LLVMAddAttributeAtIndex)(leaf, u32::MAX, (a.LLVMCreateEnumAttribute)(m.ctx, kind, 0));
        symbols.leaves.insert(site.symbol, leaf);
        leaf
    };
    let name = |prefix| emit.name(prefix);
    let fast = (a.LLVMAppendBasicBlockInContext)(m.ctx, f, name("fast").as_ptr());
    let guard = if next.len() == 1 && site.disjoint_pairs.is_empty() {
        (a.LLVMInstructionEraseFromParent)(branch);
        pre
    } else {
        let guard = (a.LLVMAppendBasicBlockInContext)(m.ctx, f, name("guard").as_ptr());
        (a.LLVMSetSuccessor)(branch, edge as u32, guard);
        guard
    };
    (a.LLVMPositionBuilderAtEnd)(b, guard);
    let len = args[site.length];
    let constant = |n| (a.LLVMConstInt)(len_ty, n, 0);
    let mut ok = (a.LLVMBuildICmp)(b, 35, len, constant(site.threshold), name("ok").as_ptr()); // LLVMIntUGE
    for pair in &site.disjoint_pairs {
        ok = (extra.LLVMBuildAnd)(b, ok, emit.disjoint(pair)?, name("ok").as_ptr());
    }
    (a.LLVMBuildCondBr)(b, ok, fast, header);
    (a.LLVMPositionBuilderAtEnd)(b, fast);
    if site.stride > 1 {
        let tail = (a.LLVMBuildURem)(b, len, constant(site.stride), name("rem").as_ptr());
        args[site.length] = (a.LLVMBuildSub)(b, len, tail, name("len").as_ptr());
    }
    let result = if site.output == "()" {
        CString::default()
    } else {
        name("res")
    };
    let call = (a.LLVMBuildCall2)(
        b,
        ty,
        leaf,
        args.as_mut_ptr(),
        args.len() as u32,
        result.as_ptr(),
    );
    // LLVM signless integer types do not encode the System V extension.
    // Attribute index zero is the result, arguments start at one.
    for (index, input) in std::iter::once(&site.output)
        .chain(&site.inputs)
        .enumerate()
    {
        let ext = match *input {
            "u8" => c"zeroext",
            "i8" => c"signext",
            _ => continue,
        };
        let kind = (a.LLVMGetEnumAttributeKindForName)(ext.as_ptr(), ext.count_bytes());
        let attr = (a.LLVMCreateEnumAttribute)(m.ctx, kind, 0);
        (a.LLVMAddAttributeAtIndex)(leaf, index as u32, attr);
        (a.LLVMAddCallSiteAttribute)(call, index as u32, attr);
    }
    // Search flags and the split branch use the raw, slice-relative index.
    // The cursor supplied by post_add only affects the escaping offsets.
    let found = needs_found.then(|| (a.LLVMBuildICmp)(b, 36, call, len, name("found").as_ptr())); // ult
    let not_found =
        needs_not_found.then(|| (a.LLVMBuildICmp)(b, 32, call, len, name("not_found").as_ptr())); // eq
    let result = if let Some(seed) = post_add {
        let add = if matches!(site.output, "f32" | "f64") {
            type Add = unsafe extern "C" fn(Handle, Handle, Handle, *const c_char) -> Handle;
            std::mem::transmute::<Handle, Add>(fp_builder(a, c"LLVMBuildFAdd")?)
        } else {
            extra.LLVMBuildAdd
        };
        add(b, seed, call, name("final").as_ptr())
    } else {
        call
    };
    // In v2, $result_ptr uses the original buffer with post_add, or the
    // slice start without it. A paired $end_ptr shares those coordinates.
    // In v1, post_add only adjusted the integer result.
    let end_offset = if let Some(cursor) = post_add.filter(|_| paired_pointers) {
        (extra.LLVMBuildAdd)(b, cursor, len, name("limit").as_ptr())
    } else {
        len
    };
    let path = FastPath {
        function: f,
        block: fast,
        region,
        found,
        not_found,
        result,
        ptr_offset: if site.legacy { call } else { result },
        end_offset,
        base,
    };
    if let (Some(hit), Some((_, bindings))) = (early, &site.early) {
        (a.LLVMBuildCondBr)(b, found.ok_or("missing search comparison")?, hit, exit);
        emit.bind_exit(&path, exit, &site.incoming)?;
        emit.bind_exit(&path, hit, bindings)?;
    } else {
        (a.LLVMBuildBr)(b, exit);
        emit.bind_exit(&path, exit, &site.incoming)?;
    }
    if guard != pre {
        split_phis(a, b, header, pre, guard)
    }
    Ok(())
}

pub fn apply(m: &mut Module, sites: Vec<Site>) -> Result<()> {
    if !(is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("bmi1")
        && is_x86_feature_detected!("popcnt"))
    {
        return Err("native leaves require AVX2, BMI1 and POPCNT".into());
    }
    let mut targets = HashSet::new();
    for site in &sites {
        if site.requires_fma && !is_x86_feature_detected!("fma") {
            return Err("fused floating-point leaves require FMA".into());
        }
        if !targets.insert((site.function, site.preheader, site.header)) {
            return Err("duplicate rewrite edge".into());
        }
    }
    let extra = builders::Api::open(m.api)?;
    let mut symbols = Symbols::default();
    unsafe {
        let b = (m.api.LLVMCreateBuilderInContext)(m.ctx);
        let rc = sites
            .into_iter()
            .enumerate()
            .try_for_each(|(i, s)| rewrite(m, &extra, b, &mut symbols, s, i));
        (m.api.LLVMDisposeBuilder)(b);
        rc
    }
}

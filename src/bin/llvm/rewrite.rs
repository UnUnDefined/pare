//! Mutate a verified module in memory. A plan authorizes the semantics of a
//! region. LLVM checks the resulting SSA, types, dominance and PHI coverage.
use super::{
    api::{Api, Handle, Module},
    plan::Site,
    Result,
};
use std::{
    collections::{HashMap, HashSet},
    ffi::CString,
};

#[derive(Default)]
struct Locals {
    values: HashMap<String, Handle>,
    blocks: HashMap<String, Handle>,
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
        if let Some(bb) = block {
            self.blocks.insert(name, bb);
        } else {
            self.values.insert(format!("%{name}"), v);
        }
        Ok(())
    }
    unsafe fn collect(m: &Module, f: Handle) -> Result<Self> {
        let mut l = Self::default();
        let a = m.api;
        let mut arg = (a.LLVMGetFirstParam)(f);
        while !arg.is_null() {
            l.record(a, arg, None)?;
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

unsafe fn abi_type(m: &Module, ty: &str) -> Result<Handle> {
    let a = m.api;
    Ok(match ty {
        "()" => (a.LLVMVoidTypeInContext)(m.ctx),
        "usize" | "u64" => (a.LLVMIntTypeInContext)(m.ctx, 64),
        "i32" | "u32" => (a.LLVMIntTypeInContext)(m.ctx, 32),
        "u8" => (a.LLVMIntTypeInContext)(m.ctx, 8),
        "f32" => (a.LLVMFloatTypeInContext)(m.ctx),
        p if p.starts_with('*') => (a.LLVMPointerTypeInContext)(m.ctx, 0),
        _ => return Err(format!("unsupported cert type {ty}").into()),
    })
}

unsafe fn successors(a: &Api, term: Handle) -> Vec<Handle> {
    (0..(a.LLVMGetNumSuccessors)(term))
        .map(|i| (a.LLVMGetSuccessor)(term, i))
        .collect()
}

// Require a cyclic region with one boundary. Reject e.g. an early return,
// an unwind out of the loop, or an edge back into the preheader.
unsafe fn region(a: &Api, pre: Handle, head: Handle, exit: Handle) -> Result<()> {
    let mut seen = HashSet::new();
    let mut work = vec![head];
    let mut edges = HashMap::new();
    while let Some(bb) = work.pop() {
        if bb == exit || !seen.insert(bb) {
            continue;
        }
        let term = (a.LLVMGetBasicBlockTerminator)(bb);
        if bb == pre || (a.LLVMIsABranchInst)(term).is_null() {
            return Err("unexpected loop exit or non-branch in region".into());
        }
        let next = successors(a, term);
        work.extend(&next);
        edges.insert(bb, next);
    }
    let mut live = HashSet::from([exit]);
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
    if live.len() != seen.len() + 1 {
        return Err("unreachable exit".into());
    }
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
    Ok(())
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

unsafe fn rewrite(
    m: &Module,
    b: Handle,
    leaves: &mut HashMap<String, Handle>,
    site: Site,
    id: usize,
) -> Result<()> {
    let a = m.api;
    let f = (a.LLVMGetNamedFunction)(m.raw, CString::new(site.function)?.as_ptr());
    if f.is_null() {
        return Err(format!("missing function {}", site.function).into());
    }
    let locals = Locals::collect(m, f)?;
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
    region(a, pre, header, exit)?;
    let mut types = site
        .inputs
        .iter()
        .map(|ty| abi_type(m, ty))
        .collect::<Result<Vec<_>>>()?;
    let mut args = site
        .args
        .iter()
        .map(|v| locals.value(v))
        .collect::<Result<Vec<_>>>()?;
    for (val, ty) in args.iter().zip(&types) {
        if (a.LLVMTypeOf)(*val) != *ty {
            return Err("SSA argument does not match certificate ABI".into());
        }
    }
    let ret = abi_type(m, site.output)?;
    let ty = (a.LLVMFunctionType)(ret, types.as_mut_ptr(), types.len() as u32, 0);
    let leaf = if let Some(&leaf) = leaves.get(&site.symbol) {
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
        leaves.insert(site.symbol, leaf);
        leaf
    };
    let name = |prefix: &str| CString::new(format!("pare.{prefix}.{id}")).unwrap();
    let mut fast = (a.LLVMAppendBasicBlockInContext)(m.ctx, f, name("fast").as_ptr());
    let guard = if next.len() == 1 {
        (a.LLVMInstructionEraseFromParent)(branch);
        pre
    } else {
        let guard = (a.LLVMAppendBasicBlockInContext)(m.ctx, f, name("guard").as_ptr());
        (a.LLVMSetSuccessor)(branch, edge as u32, guard);
        guard
    };
    (a.LLVMPositionBuilderAtEnd)(b, guard);
    let len = args[site.length];
    let len_ty = types[site.length];
    if len_ty == abi_type(m, "u32")? && site.threshold > u32::MAX as u64 {
        return Err("threshold overflow".into());
    }
    let constant = |n| (a.LLVMConstInt)(len_ty, n, 0);
    let ok = (a.LLVMBuildICmp)(b, 35, len, constant(site.threshold), name("ok").as_ptr()); // LLVMIntUGE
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
    // System V passes narrow unsigned C arguments zero-extended.
    for (i, input) in site.inputs.iter().enumerate() {
        if *input == "u8" {
            let kind = (a.LLVMGetEnumAttributeKindForName)(c"zeroext".as_ptr(), 7);
            let attr = (a.LLVMCreateEnumAttribute)(m.ctx, kind, 0);
            let index = i as u32 + 1;
            (a.LLVMAddAttributeAtIndex)(leaf, index, attr);
            (a.LLVMAddCallSiteAttribute)(call, index, attr);
        }
    }
    (a.LLVMBuildBr)(b, exit);
    for (dest, src) in site.incoming {
        let mut phi = locals.value(dest)?;
        let mut value = if src == "$result" {
            call
        } else {
            locals.value(src)?
        };
        if (a.LLVMIsAPHINode)(phi).is_null() || (a.LLVMGetInstructionParent)(phi) != exit {
            // The old result may dominate a direct return without going
            // through an LCSSA PHI. Merge it only on the original edges.
            let term = (a.LLVMGetBasicBlockTerminator)(exit);
            if src != "$result"
                || (a.LLVMIsAReturnInst)(term).is_null()
                || (a.LLVMGetNumOperands)(term) != 1
                || (a.LLVMGetOperand)(term, 0) != phi
                || (a.LLVMTypeOf)(phi) != ret
            {
                return Err(format!("invalid exit result {dest}").into());
            }
            (a.LLVMPositionBuilderBefore)(b, (a.LLVMGetFirstInstruction)(exit));
            let merged = (a.LLVMBuildPhi)(b, ret, name("merge").as_ptr());
            let mut from = (a.LLVMGetFirstBasicBlock)(f);
            while !from.is_null() {
                if from != fast {
                    for successor in successors(a, (a.LLVMGetBasicBlockTerminator)(from)) {
                        if successor == exit {
                            (a.LLVMAddIncoming)(merged, &mut phi, &mut from, 1);
                        }
                    }
                }
                from = (a.LLVMGetNextBasicBlock)(from);
            }
            (a.LLVMSetOperand)(term, 0, merged);
            phi = merged;
        }
        if (a.LLVMGetInstructionParent)(phi) != exit || (a.LLVMTypeOf)(phi) != (a.LLVMTypeOf)(value)
        {
            return Err(format!("invalid exit PHI binding {dest}").into());
        }
        (a.LLVMAddIncoming)(phi, &mut value, &mut fast, 1);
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
        if !targets.insert((site.function, site.preheader, site.header)) {
            return Err("duplicate rewrite edge".into());
        }
    }
    let mut leaves = HashMap::new();
    unsafe {
        let b = (m.api.LLVMCreateBuilderInContext)(m.ctx);
        let rc = sites
            .into_iter()
            .enumerate()
            .try_for_each(|(i, s)| rewrite(m, b, &mut leaves, s, i));
        (m.api.LLVMDisposeBuilder)(b);
        rc
    }
}

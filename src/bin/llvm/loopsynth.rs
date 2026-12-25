//! Recheck the exact translated buffer and every caller in rustc's LLVM.
//! A module-wide union of features is unsound after ThinLTO import.
use super::{api::Module, sha256, Result};

pub fn validate(module: &Module, ir: &[u8], expected: &str, vector: bool) -> Result<()> {
    let family = if vector { "CEGIS" } else { "LoopSynth" };
    let prefix: &[u8] = if vector { b"__pare_cv_" } else { b"__pare_ls_" };
    if sha256::sha256_hex(ir) != expected {
        return Err(format!("{family} translated IR digest mismatch").into());
    }
    let api = module.api;
    let mut called = false;
    // SAFETY: The module owns the function, use and instruction handles.
    // No mutations occur during traversal.
    unsafe {
        let mut f = (api.LLVMGetFirstFunction)(module.raw);
        while !f.is_null() {
            let leaf = f;
            f = (api.LLVMGetNextFunction)(f);
            let mut len = 0;
            let p = (api.LLVMGetValueName2)(leaf, &mut len);
            if len == 0 {
                continue;
            }
            let name = std::slice::from_raw_parts(p.cast::<u8>(), len);
            let Some(kind) = name.strip_prefix(prefix) else {
                continue;
            };
            let required = if vector {
                if kind.len() != 66
                    || kind[1] != b'_'
                    || !kind[2..].iter().all(u8::is_ascii_hexdigit)
                {
                    return Err("invalid CEGIS symbol".into());
                }
                let mask = (kind[0] as char)
                    .to_digit(16)
                    .filter(|n| n & 1 == 1)
                    .ok_or("missing CEGIS AVX2 feature")?;
                ["avx2", "bmi", "popcnt", "gfni"]
                    .into_iter()
                    .enumerate()
                    .filter_map(|(i, name)| (mask & (1 << i) != 0).then_some(name))
                    .collect::<Vec<_>>()
            } else {
                match kind {
                    b"adx_add_carry" | b"adx_mul_acc" => ["adx", "bmi2"],
                    s if s.starts_with(b"avx2_") => ["avx2", "bmi"],
                    _ => return Err("unknown LoopSynth leaf".into()),
                }
                .to_vec()
            };
            if (api.LLVMIsDeclaration)(leaf) == 0 {
                return Err(format!("{family} leaf already defined").into());
            }
            let mut usage = (api.LLVMGetFirstUse)(leaf);
            while !usage.is_null() {
                let inst = (api.LLVMGetUser)(usage);
                if (api.LLVMIsAInstruction)(inst).is_null() {
                    return Err(format!("indirect {family} leaf use").into());
                }
                let direct = !(api.LLVMIsACallInst)(inst).is_null()
                    || (!vector && !(api.LLVMIsAInvokeInst)(inst).is_null());
                // The callee is the final operand. Passing the leaf as data,
                // even to the same call, would let an unchecked caller use it.
                if !direct
                    || (api.LLVMGetCalledValue)(inst) != leaf
                    || (0..(api.LLVMGetNumOperands)(inst) - 1)
                        .any(|i| (api.LLVMGetOperand)(inst, i as u32) == leaf)
                {
                    return Err(format!("indirect {family} call").into());
                }
                if vector {
                    // All live certificates are for one exact group. A store
                    // takes two pointers, a read takes one and may have a
                    // trailing zero-extended i8 parameter.
                    let argc = (api.LLVMGetNumArgOperands)(inst);
                    if !(2..=3).contains(&argc) {
                        return Err("invalid CEGIS arity".into());
                    }
                    let ptr = (api.LLVMPointerTypeInContext)(module.ctx, 0);
                    let arg = |i| (api.LLVMGetOperand)(inst, i);
                    let size = if (api.LLVMTypeOf)(arg(1)) == ptr {
                        2
                    } else {
                        1
                    };
                    if (api.LLVMTypeOf)(arg(0)) != ptr
                        || argc <= size
                        || arg(size)
                            != (api.LLVMConstInt)((api.LLVMIntTypeInContext)(module.ctx, 64), 32, 0)
                        || (argc > size + 1
                            && (api.LLVMTypeOf)(arg(2))
                                != (api.LLVMIntTypeInContext)(module.ctx, 8))
                    {
                        return Err("expected CEGIS 32-byte group".into());
                    }
                }
                let caller = (api.LLVMGetBasicBlockParent)((api.LLVMGetInstructionParent)(inst));
                let attrs = module
                    .attribute(caller, c"target-features")
                    .unwrap_or_default();
                let features = std::str::from_utf8(attrs)?;
                for &feat in &required {
                    if !features
                        .split(',')
                        .any(|x| x.strip_prefix('+') == Some(feat))
                        || features
                            .split(',')
                            .any(|x| x.strip_prefix('-') == Some(feat))
                    {
                        return Err(format!("{family} caller lacks +{feat}").into());
                    }
                }
                called = true;
                usage = (api.LLVMGetNextUse)(usage);
            }
        }
    }
    if !called {
        return Err(format!("missing {family} call").into());
    }
    module.verify()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::Api;

    #[test]
    fn leaf_must_be_called_directly_by_an_enabled_function() -> Result<()> {
        let api = Api::open()?;
        for (body, features, ok) in [
            (
                "call void @__pare_ls_adx_add_carry(ptr null)",
                "+adx,+bmi2",
                true,
            ),
            (
                "call void @__pare_ls_adx_add_carry(ptr null)",
                "+adx,-bmi2",
                false,
            ),
            (
                "store ptr @__pare_ls_adx_add_carry, ptr %dest",
                "+adx,+bmi2",
                false,
            ),
            (
                "call void @__pare_ls_adx_add_carry(ptr @__pare_ls_adx_add_carry)",
                "+adx,+bmi2",
                false,
            ),
        ] {
            let ir = format!(
                r#"target triple = "x86_64-unknown-linux-gnu"
                declare void @__pare_ls_adx_add_carry(ptr)
                define void @f(ptr %dest) "target-features"="{features}" {{
                    {body}
                    ret void
                }}"#
            );
            let ir = ir.as_bytes();
            let module = api.parse(ir)?;
            assert_eq!(
                validate(&module, ir, &sha256::sha256_hex(ir), false).is_ok(),
                ok,
                "{body}"
            );
        }
        Ok(())
    }
}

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
    let mut count = 0;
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
                if vector {
                    if (api.LLVMIsACallInst)(inst).is_null()
                        || (api.LLVMGetCalledValue)(inst) != leaf
                    {
                        return Err("indirect CEGIS call".into());
                    }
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
                count += 1;
                usage = (api.LLVMGetNextUse)(usage);
            }
        }
    }
    if count == 0 {
        return Err(format!("missing {family} call").into());
    }
    module.verify()
}

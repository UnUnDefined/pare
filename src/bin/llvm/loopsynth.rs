//! Recheck the exact translated buffer and every caller in rustc's LLVM.
//! A module-wide union of features is unsound after ThinLTO import.
use super::{api::Module, sha256, Result};

pub fn validate(module: &Module, ir: &[u8], expected: &str) -> Result<()> {
    if sha256::sha256_hex(ir) != expected {
        return Err("LoopSynth translated IR digest mismatch".into());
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
            let Some(kind) = name.strip_prefix(b"__pare_ls_") else {
                continue;
            };
            let required = match kind {
                b"adx_add_carry" | b"adx_mul_acc" => ["adx", "bmi2"],
                s if s.starts_with(b"avx2_") => ["avx2", "bmi"],
                _ => return Err("unknown LoopSynth leaf".into()),
            };
            if (api.LLVMIsDeclaration)(leaf) == 0 {
                return Err("LoopSynth leaf already defined".into());
            }
            let mut usage = (api.LLVMGetFirstUse)(leaf);
            while !usage.is_null() {
                let inst = (api.LLVMGetUser)(usage);
                if (api.LLVMIsAInstruction)(inst).is_null() {
                    return Err("indirect LoopSynth leaf use".into());
                }
                let caller = (api.LLVMGetBasicBlockParent)((api.LLVMGetInstructionParent)(inst));
                let attrs = module
                    .attribute(caller, c"target-features")
                    .unwrap_or_default();
                let features = std::str::from_utf8(attrs)?;
                for feat in required {
                    if !features
                        .split(',')
                        .any(|x| x.strip_prefix('+') == Some(feat))
                        || features
                            .split(',')
                            .any(|x| x.strip_prefix('-') == Some(feat))
                    {
                        return Err(format!("LoopSynth caller lacks +{feat}").into());
                    }
                }
                count += 1;
                usage = (api.LLVMGetNextUse)(usage);
            }
        }
    }
    if count == 0 {
        return Err("missing LoopSynth call".into());
    }
    module.verify()
}

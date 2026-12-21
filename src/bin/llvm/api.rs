//! The C ABI supplied by this rustc. Never mix contexts or link a system LLVM.
use super::Result;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::os::unix::ffi::OsStrExt;
use std::{
    env, fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    ptr,
    sync::OnceLock,
};

pub type Handle = *mut c_void;
type Str = *const c_char;
type Message = *mut c_char;

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(path: Str, flags: c_int) -> Handle;
    fn dlsym(handle: Handle, name: Str) -> Handle;
    fn dlerror() -> Str;
}

// All pointers live for this single invocation. Do not unload the DSO while
// LLVM has registered process-exit handlers.
macro_rules! api {
    ($($name:ident ($($arg:ty),*) $(-> $ret:ty)?;)*) => {
        #[allow(non_snake_case)]
        pub struct Api {
            $(pub $name: unsafe extern "C" fn($($arg),*) $(-> $ret)?,)*
        }
        impl Api {
            unsafe fn load(handle:Handle) -> Result<Self> {
                Ok(Self { $($name: {
                    let p = dlsym(handle, concat!(stringify!($name), "\0").as_ptr().cast());
                    if p.is_null() { return Err(concat!("missing ",stringify!($name)).into()); }
                    std::mem::transmute::<Handle, unsafe extern "C" fn($($arg),*) $(-> $ret)?>(p)
                },)* })
            }
        }
    }
}

api! {
    LLVMParseCommandLineOptions(c_int,*const Str,Str);
    LLVMContextCreate() -> Handle;
    LLVMContextDispose(Handle);
    LLVMDisposeMessage(Message);
    LLVMDisposeModule(Handle);
    LLVMCreateMemoryBufferWithMemoryRangeCopy(Str, usize, Str) -> Handle;
    LLVMParseIRInContext(Handle, Handle, *mut Handle, *mut Message) -> c_int;
    LLVMVerifyModule(Handle, c_int, *mut Message) -> c_int;
    LLVMPrintModuleToFile(Handle, Str, *mut Message) -> c_int;
    LLVMGetTarget(Handle) -> Str;
    LLVMWriteBitcodeToMemoryBuffer(Handle) -> Handle;
    LLVMDisposeMemoryBuffer(Handle);
    LLVMGetBufferStart(Handle) -> Str;
    LLVMGetBufferSize(Handle) -> usize;
    LLVMGetSourceFileName(Handle, *mut usize) -> Str;
    LLVMSetModuleIdentifier(Handle, Str, usize);
    LLVMInitializeX86TargetInfo();
    LLVMInitializeX86Target();
    LLVMInitializeX86TargetMC();
    LLVMInitializeX86AsmPrinter();
    LLVMInitializeX86AsmParser();
    LLVMGetTargetFromTriple(Str, *mut Handle, *mut Message) -> c_int;
    LLVMGetHostCPUName() -> Message;
    LLVMGetHostCPUFeatures() -> Message;
    LLVMCreateTargetMachine(Handle, Str, Str, Str, c_int, c_int, c_int) -> Handle;
    LLVMDisposeTargetMachine(Handle);
    LLVMTargetMachineEmitToFile(Handle, Handle, Str, c_int, *mut Message) -> c_int;
    LLVMRunPassesOnFunction(Handle,Str,Handle,Handle) -> Handle;
    LLVMCreatePassBuilderOptions() -> Handle;
    LLVMDisposePassBuilderOptions(Handle);
    LLVMPassBuilderOptionsSetLoopVectorization(Handle,c_int);
    LLVMPassBuilderOptionsSetSLPVectorization(Handle,c_int);
    LLVMPassBuilderOptionsSetLoopUnrolling(Handle,c_int);
    LLVMGetErrorMessage(Handle) -> Message;
    LLVMDisposeErrorMessage(Message);
    LLVMGetStringAttributeAtIndex(Handle,c_uint,Str,c_uint) -> Handle;
    LLVMGetStringAttributeValue(Handle,*mut c_uint) -> Str;
    LLVMRemoveStringAttributeAtIndex(Handle,c_uint,Str,c_uint);
    LLVMGetFirstGlobal(Handle) -> Handle;
    LLVMGetNextGlobal(Handle) -> Handle;
    LLVMGetLinkage(Handle) -> c_int;
    LLVMIsGlobalConstant(Handle) -> c_int;
    LLVMIsThreadLocal(Handle) -> c_int;
    LLVMGetInitializer(Handle) -> Handle;
    LLVMIsNull(Handle) -> c_int;
    LLVMIsAConstantDataSequential(Handle) -> Handle;
    LLVMIsConstantString(Handle) -> c_int;
    LLVMGetAsString(Handle,*mut usize) -> Str;
    LLVMIsAGlobalValue(Handle) -> Handle;
    LLVMGetUnnamedAddress(Handle) -> c_int;
    LLVMGetModuleDataLayout(Handle) -> Handle;
    LLVMABISizeOfType(Handle,Handle) -> u64;
    LLVMGetFirstFunction(Handle) -> Handle;
    LLVMGetNextFunction(Handle) -> Handle;
    LLVMGetEnumAttributeAtIndex(Handle,c_uint,c_uint) -> Handle;
    LLVMIsDeclaration(Handle) -> c_int;
    LLVMGetSection(Handle) -> Str;
    LLVMSetSection(Handle,Str);
    LLVMGetNamedFunction(Handle, Str) -> Handle;
    LLVMGetFirstParam(Handle) -> Handle;
    LLVMGetNextParam(Handle) -> Handle;
    LLVMGetFirstBasicBlock(Handle) -> Handle;
    LLVMGetNextBasicBlock(Handle) -> Handle;
    LLVMBasicBlockAsValue(Handle) -> Handle;
    LLVMGetBasicBlockTerminator(Handle) -> Handle;
    LLVMGetNumSuccessors(Handle) -> c_uint;
    LLVMGetSuccessor(Handle,c_uint) -> Handle;
    LLVMSetSuccessor(Handle,c_uint,Handle);
    LLVMGetFirstInstruction(Handle) -> Handle;
    LLVMGetNextInstruction(Handle) -> Handle;
    LLVMIsAInstruction(Handle) -> Handle;
    LLVMIsAAllocaInst(Handle) -> Handle;
    LLVMIsAInvokeInst(Handle) -> Handle;
    LLVMIsALandingPadInst(Handle) -> Handle;
    LLVMIsAResumeInst(Handle) -> Handle;
    LLVMIsAIndirectBrInst(Handle) -> Handle;
    LLVMIsACallBrInst(Handle) -> Handle;
    LLVMIsACallInst(Handle) -> Handle;
    LLVMGetCalledValue(Handle) -> Handle;
    LLVMGetNumArgOperands(Handle) -> c_uint;
    LLVMGetFirstUse(Handle) -> Handle;
    LLVMGetNextUse(Handle) -> Handle;
    LLVMGetUser(Handle) -> Handle;
    LLVMGetOperandUse(Handle,c_uint) -> Handle;
    LLVMIsABranchInst(Handle) -> Handle;
    LLVMIsAReturnInst(Handle) -> Handle;
    LLVMGetNumOperands(Handle) -> c_int;
    LLVMGetOperand(Handle,c_uint) -> Handle;
    LLVMSetOperand(Handle,c_uint,Handle);
    LLVMIsAPHINode(Handle) -> Handle;
    LLVMGetValueName2(Handle,*mut usize) -> Str;
    LLVMSetValueName2(Handle,Str,usize);
    LLVMGetInstructionParent(Handle) -> Handle;
    LLVMGetBasicBlockParent(Handle) -> Handle;
    LLVMTypeOf(Handle) -> Handle;
    LLVMVoidTypeInContext(Handle) -> Handle;
    LLVMIntTypeInContext(Handle,c_uint) -> Handle;
    LLVMFloatTypeInContext(Handle) -> Handle;
    LLVMPointerTypeInContext(Handle,c_uint) -> Handle;
    LLVMFunctionType(Handle,*mut Handle,c_uint,c_int) -> Handle;
    LLVMAddFunction(Handle,Str,Handle) -> Handle;
    LLVMSetVisibility(Handle,c_int);
    LLVMGetEnumAttributeKindForName(Str,usize) -> c_uint;
    LLVMCreateEnumAttribute(Handle,c_uint,u64) -> Handle;
    LLVMAddAttributeAtIndex(Handle,c_uint,Handle);
    LLVMAddCallSiteAttribute(Handle,c_uint,Handle);
    LLVMCreateBuilderInContext(Handle) -> Handle;
    LLVMDisposeBuilder(Handle);
    LLVMPositionBuilderAtEnd(Handle,Handle);
    LLVMSetCurrentDebugLocation2(Handle,Handle);
    LLVMPositionBuilderBefore(Handle,Handle);
    LLVMAppendBasicBlockInContext(Handle,Handle,Str) -> Handle;
    LLVMInstructionClone(Handle) -> Handle;
    LLVMInsertIntoBuilder(Handle,Handle);
    LLVMGetPoison(Handle) -> Handle;
    LLVMInstructionEraseFromParent(Handle);
    LLVMBuildICmp(Handle,c_int,Handle,Handle,Str) -> Handle;
    LLVMConstInt(Handle,u64,c_int) -> Handle;
    LLVMBuildURem(Handle,Handle,Handle,Str) -> Handle;
    LLVMBuildNot(Handle,Handle,Str) -> Handle;
    LLVMBuildXor(Handle,Handle,Handle,Str) -> Handle;
    LLVMBuildShl(Handle,Handle,Handle,Str) -> Handle;
    LLVMBuildLShr(Handle,Handle,Handle,Str) -> Handle;
    LLVMBuildUDiv(Handle,Handle,Handle,Str) -> Handle;
    LLVMBuildZExt(Handle,Handle,Handle,Str) -> Handle;
    LLVMBuildSExt(Handle,Handle,Handle,Str) -> Handle;
    LLVMBuildTrunc(Handle,Handle,Handle,Str) -> Handle;
    LLVMBuildSelect(Handle,Handle,Handle,Handle,Str) -> Handle;
    LLVMBuildSub(Handle,Handle,Handle,Str) -> Handle;
    LLVMBuildCondBr(Handle,Handle,Handle,Handle) -> Handle;
    LLVMBuildCall2(Handle,Handle,Handle,*mut Handle,c_uint,Str) -> Handle;
    LLVMBuildBr(Handle,Handle) -> Handle;
    LLVMCountIncoming(Handle) -> c_uint;
    LLVMGetIncomingBlock(Handle,c_uint) -> Handle;
    LLVMGetIncomingValue(Handle,c_uint) -> Handle;
    LLVMAddIncoming(Handle,*mut Handle,*mut Handle,c_uint);
    LLVMBuildPhi(Handle,Handle,Str) -> Handle;
    LLVMReplaceAllUsesWith(Handle,Handle);
}

static LLVM_LIB: OnceLock<PathBuf> = OnceLock::new();

impl Api {
    pub fn open() -> Result<Self> {
        let rustc = env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let out = Command::new(rustc).args(["--print", "sysroot"]).output()?;
        if !out.status.success() {
            return Err("rustc --print sysroot failed".into());
        }
        let dir = Path::new(std::str::from_utf8(&out.stdout)?.trim()).join("lib");
        let mut paths = Vec::new();
        for entry in fs::read_dir(&dir)? {
            let path = entry?.path();
            if path
                .file_name()
                .unwrap()
                .as_encoded_bytes()
                .starts_with(b"libLLVM.so.")
            {
                paths.push(path.canonicalize()?);
            }
        }
        paths.sort();
        paths.dedup();
        let [path] = paths.as_slice() else {
            return Err(format!("expected one rustc libLLVM.so.*, found {paths:?}").into());
        };
        LLVM_LIB.get_or_init(|| dir);
        let name = CString::new(path.as_os_str().as_encoded_bytes())?;
        unsafe {
            let handle = dlopen(name.as_ptr(), 2); // RTLD_NOW, local
            if handle.is_null() {
                return Err(CStr::from_ptr(dlerror())
                    .to_string_lossy()
                    .into_owned()
                    .into());
            }
            let mut api = Self::load(handle)?;
            // A builder can be reused across functions. AtEnd retains the
            // previous insertion point's !dbg, which can name an unrelated
            // DISubprogram in a post-LTO module. Synthetic blocks start clean.
            type BuilderOp = unsafe extern "C" fn(Handle, Handle);
            static POSITION: std::sync::OnceLock<(BuilderOp, BuilderOp)> =
                std::sync::OnceLock::new();
            unsafe extern "C" fn position(builder: Handle, block: Handle) {
                let (at_end, location) = POSITION.get().unwrap();
                at_end(builder, block);
                location(builder, ptr::null_mut());
            }
            POSITION.get_or_init(|| {
                (
                    api.LLVMPositionBuilderAtEnd,
                    api.LLVMSetCurrentDebugLocation2,
                )
            });
            api.LLVMPositionBuilderAtEnd = position;
            // Match pare_tv. Distinct rustc locals can share a 1024-byte prefix.
            static OPTIONS: std::sync::Once = std::sync::Once::new();
            OPTIONS.call_once(|| {
                let args = [
                    c"pare-llvm".as_ptr(),
                    c"--non-global-value-max-name-size=-1".as_ptr(),
                    c"-preserve-ll-uselistorder".as_ptr(),
                    c"-preserve-bc-uselistorder".as_ptr(),
                    c"-function-sections".as_ptr(),
                    c"-data-sections".as_ptr(),
                    c"-x86-relax-relocations=false".as_ptr(),
                    c"-trap-unreachable".as_ptr(),
                    c"-no-trap-after-noreturn".as_ptr(),
                ];
                (api.LLVMParseCommandLineOptions)(args.len() as c_int, args.as_ptr(), ptr::null());
            });
            Ok(api)
        }
    }
    unsafe fn check(&self, failed: c_int, message: Message) -> Result<()> {
        if !message.is_null() {
            let text = CStr::from_ptr(message).to_string_lossy().into_owned();
            (self.LLVMDisposeMessage)(message);
            if failed != 0 {
                return Err(text.into());
            }
        }
        if failed != 0 {
            return Err("LLVM operation failed".into());
        }
        Ok(())
    }

    pub fn parse<'a>(&'a self, ir: &[u8]) -> Result<Module<'a>> {
        unsafe {
            let ctx = (self.LLVMContextCreate)();
            let buffer = (self.LLVMCreateMemoryBufferWithMemoryRangeCopy)(
                ir.as_ptr().cast(),
                ir.len(),
                c"input.ll".as_ptr(),
            );
            let mut raw = ptr::null_mut();
            let mut msg = ptr::null_mut();
            // This entry point consumes the memory buffer, including on error.
            let rc = (self.LLVMParseIRInContext)(ctx, buffer, &mut raw, &mut msg);
            if let Err(e) = self.check(rc, msg) {
                (self.LLVMContextDispose)(ctx);
                return Err(e);
            }
            let m = Module {
                api: self,
                ctx,
                raw,
            };
            m.verify()?;
            if CStr::from_ptr((self.LLVMGetTarget)(raw)).to_bytes() != b"x86_64-unknown-linux-gnu" {
                return Err("expected x86_64-unknown-linux-gnu IR".into());
            }
            Ok(m)
        }
    }
}

pub struct Module<'a> {
    pub api: &'a Api,
    pub ctx: Handle,
    pub raw: Handle,
}
impl Drop for Module<'_> {
    fn drop(&mut self) {
        unsafe {
            (self.api.LLVMDisposeModule)(self.raw);
            (self.api.LLVMContextDispose)(self.ctx)
        }
    }
}
impl Module<'_> {
    pub fn verify(&self) -> Result<()> {
        unsafe {
            let mut msg = ptr::null_mut();
            let rc = (self.api.LLVMVerifyModule)(self.raw, 2, &mut msg); // LLVMReturnStatusAction
            self.api.check(rc, msg)
        }
    }

    // Bitcode stores source_filename, while LLVM assigns the input buffer
    // name as the module ID. Restore the rustc CGU identity for module_ir.
    pub fn restore_module_id(&self) -> Result<()> {
        unsafe {
            let mut len = 0;
            let name = (self.api.LLVMGetSourceFileName)(self.raw, &mut len);
            if len == 0 {
                return Err("bitcode has no source filename".into());
            }
            (self.api.LLVMSetModuleIdentifier)(self.raw, name, len);
        }
        Ok(())
    }

    pub fn print(&self, path: &CStr) -> Result<()> {
        unsafe {
            let mut msg = ptr::null_mut();
            let rc = (self.api.LLVMPrintModuleToFile)(self.raw, path.as_ptr(), &mut msg);
            self.api.check(rc, msg)
        }
    }

    fn functions(&self) -> impl Iterator<Item = Handle> + '_ {
        let a = self.api;
        unsafe {
            let mut f = (a.LLVMGetFirstFunction)(self.raw);
            std::iter::from_fn(move || {
                if f.is_null() {
                    return None;
                }
                let current = f;
                f = (a.LLVMGetNextFunction)(f);
                Some(current)
            })
            .filter(|&f| (a.LLVMIsDeclaration)(f) == 0)
        }
    }

    pub(super) fn attribute(&self, f: Handle, key: &CStr) -> Option<&[u8]> {
        let a = self.api;
        unsafe {
            let attr = (a.LLVMGetStringAttributeAtIndex)(
                f,
                u32::MAX,
                key.as_ptr(),
                key.count_bytes() as u32,
            );
            if attr.is_null() {
                return None;
            }
            let mut len = 0;
            let value = (a.LLVMGetStringAttributeValue)(attr, &mut len);
            if len == 0 {
                return None;
            }
            Some(std::slice::from_raw_parts(value.cast(), len as usize))
        }
    }

    // Never promote a single #[target_feature] function to the whole module.
    // LLVM still honors distinct attributes on each definition in mixed CGUs.
    fn common_attribute(&self, key: &CStr) -> Option<&[u8]> {
        let mut funcs = self.functions();
        let value = self.attribute(funcs.next()?, key)?;
        funcs
            .all(|f| self.attribute(f, key) == Some(value))
            .then_some(value)
    }

    fn target_settings(
        &self,
        cpu: Option<&str>,
        features: Option<&str>,
    ) -> Result<(CString, CString)> {
        let a = self.api;
        unsafe {
            let host = |value: Message| {
                let text = CStr::from_ptr(value).to_owned();
                (a.LLVMDisposeMessage)(value);
                text
            };
            let cpu_name = match cpu {
                Some("native") => host((a.LLVMGetHostCPUName)()),
                Some("") => return Err("empty CPU name".into()),
                Some(name) => CString::new(name)?,
                None => CString::new(self.common_attribute(c"target-cpu").unwrap_or(b"x86-64"))?,
            };
            let mut settings = match cpu {
                Some("native") => host((a.LLVMGetHostCPUFeatures)()).into_bytes(),
                Some(_) => vec![],
                None => self
                    .common_attribute(c"target-features")
                    .unwrap_or_default()
                    .to_vec(),
            };
            if let Some(extra) = features {
                if !settings.is_empty() && !extra.is_empty() {
                    settings.push(b',');
                }
                settings.extend_from_slice(extra.as_bytes());
            }
            let settings = CString::new(settings)?;
            // Explicit CLI overrides take precedence over IR subtarget strings.
            for f in self.functions() {
                if cpu.is_some() {
                    (a.LLVMRemoveStringAttributeAtIndex)(f, u32::MAX, c"target-cpu".as_ptr(), 10);
                }
                if cpu.is_some() || features.is_some() {
                    (a.LLVMRemoveStringAttributeAtIndex)(
                        f,
                        u32::MAX,
                        c"target-features".as_ptr(),
                        15,
                    );
                }
            }
            Ok((cpu_name, settings))
        }
    }

    fn target_machine(&self, opt: i32, cpu_name: &CStr, settings: &CStr) -> Result<Handle> {
        let a = self.api;
        unsafe {
            (a.LLVMInitializeX86TargetInfo)();
            (a.LLVMInitializeX86Target)();
            (a.LLVMInitializeX86TargetMC)();
            (a.LLVMInitializeX86AsmPrinter)();
            (a.LLVMInitializeX86AsmParser)();
            let triple = (a.LLVMGetTarget)(self.raw);
            let mut target = ptr::null_mut();
            let mut msg = ptr::null_mut();
            let rc = (a.LLVMGetTargetFromTriple)(triple, &mut target, &mut msg);
            a.check(rc, msg)?;
            // LLVMRelocPIC, LLVMCodeModelDefault (small on x86-64).
            let machine = (a.LLVMCreateTargetMachine)(
                target,
                triple,
                cpu_name.as_ptr(),
                settings.as_ptr(),
                opt,
                2,
                0,
            );
            if machine.is_null() {
                return Err("cannot create native target machine".into());
            }
            Ok(machine)
        }
    }

    pub fn run_passes_on_functions(&self, funcs: &[Handle], pipeline: &CStr) -> Result<()> {
        if funcs.is_empty() {
            return Ok(());
        }
        let a = self.api;
        unsafe {
            let (cpu, features) = self.target_settings(None, None)?;
            let machine = self.target_machine(3, &cpu, &features)?;
            let options = (a.LLVMCreatePassBuilderOptions)();
            (a.LLVMPassBuilderOptionsSetLoopVectorization)(options, 1);
            (a.LLVMPassBuilderOptionsSetSLPVectorization)(options, 1);
            (a.LLVMPassBuilderOptionsSetLoopUnrolling)(options, 1);
            let mut err = None;
            for &f in funcs {
                let error = (a.LLVMRunPassesOnFunction)(f, pipeline.as_ptr(), machine, options);
                if !error.is_null() {
                    let msg = (a.LLVMGetErrorMessage)(error);
                    let text = CStr::from_ptr(msg).to_string_lossy().into_owned();
                    (a.LLVMDisposeErrorMessage)(msg);
                    err = Some(format!("LLVMRunPassesOnFunction: {text}"));
                    break;
                }
            }
            (a.LLVMDisposePassBuilderOptions)(options);
            (a.LLVMDisposeTargetMachine)(machine);
            if let Some(text) = err {
                return Err(text.into());
            }
        }
        self.verify()
    }

    fn set_section(&self, value: Handle, prefix: &[u8]) -> Result<()> {
        let a = self.api;
        unsafe {
            let current = (a.LLVMGetSection)(value);
            if !current.is_null() && *current != 0 {
                return Ok(()); // Preserve #[link_section] and LLVM metadata.
            }
            let mut len = 0;
            let name = (a.LLVMGetValueName2)(value, &mut len);
            if len == 0 {
                return Ok(());
            }
            let name = std::slice::from_raw_parts(name.cast::<u8>(), len);
            let private = (a.LLVMGetLinkage)(value) == 9; // LLVMPrivateLinkage
            let local = if private { b".L".as_slice() } else { b"" };
            let section = CString::new([prefix, local, name].concat())?;
            (a.LLVMSetSection)(value, section.as_ptr());
        }
        Ok(())
    }

    // LLVM 23's C target-machine constructor uses default TargetOptions even
    // after parsing -function-sections/-data-sections. Set explicit ELF
    // sections on definitions, leaving LLVM's mergeable constants alone.
    fn split_sections(&self) -> Result<()> {
        let a = self.api;
        unsafe {
            let cold = (a.LLVMGetEnumAttributeKindForName)(c"cold".as_ptr(), 4);
            for f in self.functions() {
                let prefix = if (a.LLVMGetEnumAttributeAtIndex)(f, u32::MAX, cold).is_null() {
                    b".text.".as_slice()
                } else {
                    b".text.unlikely."
                };
                self.set_section(f, prefix)?;
            }
            let layout = (a.LLVMGetModuleDataLayout)(self.raw);
            let mut global = (a.LLVMGetFirstGlobal)(self.raw);
            while !global.is_null() {
                let g = global;
                global = (a.LLVMGetNextGlobal)(g);
                let init = (a.LLVMGetInitializer)(g);
                if init.is_null() || (a.LLVMIsThreadLocal)(g) != 0 {
                    continue;
                }
                if (a.LLVMIsGlobalConstant)(g) == 0 {
                    self.set_section(
                        g,
                        if (a.LLVMIsNull)(init) != 0 {
                            b".bss."
                        } else {
                            b".data."
                        },
                    )?;
                } else if self.has_relocation(init) {
                    self.set_section(g, b".data.rel.ro.")?;
                } else {
                    if (a.LLVMGetUnnamedAddress)(g) == 2 {
                        let size = (a.LLVMABISizeOfType)(layout, (a.LLVMTypeOf)(init));
                        if matches!(size, 4 | 8 | 16 | 32) {
                            continue;
                        }
                        if !(a.LLVMIsAConstantDataSequential)(init).is_null()
                            && (a.LLVMIsConstantString)(init) != 0
                        {
                            let mut len = 0;
                            let data = (a.LLVMGetAsString)(init, &mut len);
                            let bytes = std::slice::from_raw_parts(data.cast::<u8>(), len);
                            if bytes.ends_with(&[0]) && !bytes[..len - 1].contains(&0) {
                                continue;
                            }
                        }
                    }
                    self.set_section(g, b".rodata.")?;
                }
            }
        }
        Ok(())
    }

    fn has_relocation(&self, init: Handle) -> bool {
        let a = self.api;
        unsafe {
            !(a.LLVMIsAGlobalValue)(init).is_null()
                || (0..(a.LLVMGetNumOperands)(init))
                    .any(|i| self.has_relocation((a.LLVMGetOperand)(init, i as u32)))
        }
    }

    // `asm` prints the assembly that the same flags would have encoded. The machine-code
    // optimizer edits that text and hands it back as module-level assembly, so both
    // directions go through this one llc invocation.
    pub fn compile(
        &self,
        path: &CStr,
        opt: i32,
        cpu: Option<&str>,
        features: Option<&str>,
        asm: bool,
    ) -> Result<()> {
        let a = self.api;
        let (cpu, features) = self.target_settings(cpu, features)?;
        // rustc's llc initializes all TargetOptions from the codegen flags,
        // including LSDA/jump table sections and non-relaxable GOTPCREL.
        // Never use a system LLVM. An isolated copy of the matching tool
        // can be placed in pare-tools/ beside pare-llvm when rustup is read-only.
        let lib = LLVM_LIB.get().unwrap();
        let bundled = lib.join("rustlib/x86_64-unknown-linux-gnu/bin/llc");
        let local = env::current_exe()?.with_file_name("pare-tools").join("llc");
        if let Some(llc) = [bundled, local].iter().find(|p| p.is_file()) {
            let mut child = Command::new(llc)
                .env("LD_LIBRARY_PATH", lib)
                .args([
                    if asm {
                        "-filetype=asm"
                    } else {
                        "-filetype=obj"
                    },
                    "-relocation-model=pic",
                    "-function-sections",
                    "-data-sections",
                    "-x86-relax-relocations=false",
                    "-trap-unreachable",
                    "-no-trap-after-noreturn",
                    "-non-global-value-max-name-size=-1",
                ])
                .arg(format!("-O{opt}"))
                .arg(format!("-mcpu={}", cpu.to_str()?))
                .arg(format!("-mattr={}", features.to_str()?))
                .arg("-o")
                .arg(std::ffi::OsStr::from_bytes(path.to_bytes()))
                .arg("-")
                .stdin(Stdio::piped())
                .spawn()?;
            // Feed the already verified module, never reopen the input path.
            let write = unsafe {
                let buf = (a.LLVMWriteBitcodeToMemoryBuffer)(self.raw);
                let data = std::slice::from_raw_parts(
                    (a.LLVMGetBufferStart)(buf).cast(),
                    (a.LLVMGetBufferSize)(buf),
                );
                let result = child.stdin.take().unwrap().write_all(data);
                (a.LLVMDisposeMemoryBuffer)(buf);
                result
            };
            let status = child.wait()?;
            if !status.success() {
                return Err(format!("llc failed: {status}").into());
            }
            return Ok(write?);
        }
        if asm {
            return Err(
                "assembly output needs rustc's own llc (llvm-tools, or pare-tools/llc)".into(),
            );
        }
        self.split_sections()?;
        unsafe {
            let machine = self.target_machine(opt, &cpu, &features)?;
            let mut msg = ptr::null_mut();
            let rc = (a.LLVMTargetMachineEmitToFile)(machine, self.raw, path.as_ptr(), 1, &mut msg);
            (a.LLVMDisposeTargetMachine)(machine);
            a.check(rc, msg)
        }
    }
}

#[test]
fn invalid_pass_returns_llvm_error() -> Result<()> {
    let api = Api::open()?;
    let module = api
        .parse(b"target triple = \"x86_64-unknown-linux-gnu\"\ndefine void @f() { ret void }\n")?;
    let f = unsafe { (api.LLVMGetNamedFunction)(module.raw, c"f".as_ptr()) };
    let err = module
        .run_passes_on_functions(&[f], c"pare-invalid-pass")
        .unwrap_err();
    assert!(err.to_string().contains("pare-invalid-pass"), "{err}");
    module.verify()
}

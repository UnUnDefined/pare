//! The C ABI supplied by this rustc. Never mix contexts or link a system LLVM.
use super::Result;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::{env, fs, path::Path, process::Command, ptr};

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

impl Api {
    pub fn open() -> Result<Self> {
        let rustc = env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let out = Command::new(rustc).args(["--print", "sysroot"]).output()?;
        if !out.status.success() {
            return Err("rustc --print sysroot failed".into());
        }
        let dir = Path::new(std::str::from_utf8(&out.stdout)?.trim()).join("lib");
        let mut paths = Vec::new();
        for entry in fs::read_dir(dir)? {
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
        let name = CString::new(path.as_os_str().as_encoded_bytes())?;
        unsafe {
            let handle = dlopen(name.as_ptr(), 2); // RTLD_NOW, local
            if handle.is_null() {
                return Err(CStr::from_ptr(dlerror())
                    .to_string_lossy()
                    .into_owned()
                    .into());
            }
            let api = Self::load(handle)?;
            // Match pare_tv. Distinct rustc locals can share a 1024-byte prefix.
            static OPTIONS: std::sync::Once = std::sync::Once::new();
            OPTIONS.call_once(|| {
                let args = [
                    c"pare-llvm".as_ptr(),
                    c"--non-global-value-max-name-size=-1".as_ptr(),
                ];
                (api.LLVMParseCommandLineOptions)(2, args.as_ptr(), ptr::null());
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

    pub fn print(&self, path: &CStr) -> Result<()> {
        unsafe {
            let mut msg = ptr::null_mut();
            let rc = (self.api.LLVMPrintModuleToFile)(self.raw, path.as_ptr(), &mut msg);
            self.api.check(rc, msg)
        }
    }

    fn native_machine(&self, opt: i32) -> Result<Handle> {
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
            let cpu = (a.LLVMGetHostCPUName)();
            let features = (a.LLVMGetHostCPUFeatures)();
            // Native CPU and features, PIC, default code model.
            let machine = (a.LLVMCreateTargetMachine)(target, triple, cpu, features, opt, 2, 0);
            (a.LLVMDisposeMessage)(cpu);
            (a.LLVMDisposeMessage)(features);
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
            let machine = self.native_machine(3)?;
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

    pub fn compile(&self, path: &CStr, opt: i32) -> Result<()> {
        let a = self.api;
        unsafe {
            let machine = self.native_machine(opt)?;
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

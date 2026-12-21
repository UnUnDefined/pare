//! Native codegen and verified edge rewrites using rustc's own LLVM C ABI.
use std::{env, ffi::CString, fs, path::PathBuf, process::ExitCode};

#[macro_use]
#[path = "llvm/api.rs"]
mod api;

// Load the additional builders from the very same local DSO as the parser.
// RTLD_DEFAULT cannot see rustc's RTLD_LOCAL symbols.
mod builders {
    use super::{api, api::Handle, Result};
    use std::ffi::{c_char, c_int};
    type Str = *const c_char;
    #[repr(C)]
    struct DlInfo {
        filename: Str,
        base: Handle,
        symbol: Str,
        address: Handle,
    }

    unsafe extern "C" {
        fn dladdr(address: Handle, info: *mut DlInfo) -> c_int;
        fn dlopen(path: Str, flags: c_int) -> Handle;
        fn dlsym(handle: Handle, name: Str) -> Handle;
        fn dlclose(handle: Handle) -> c_int;
    }

    api! {
        LLVMDoubleTypeInContext(Handle) -> Handle;
        LLVMConstNull(Handle) -> Handle;
        LLVMConstStringInContext2(Handle,Str,usize,c_int) -> Handle;
        LLVMArrayType2(Handle,u64) -> Handle;
        LLVMAddGlobal(Handle,Handle,Str) -> Handle;
        LLVMSetInitializer(Handle,Handle);
        LLVMSetGlobalConstant(Handle,c_int);
        LLVMSetLinkage(Handle,c_int);
        LLVMSetUnnamedAddress(Handle,c_int);
        LLVMSetAlignment(Handle,u32);
        LLVMBuildPtrToInt(Handle,Handle,Handle,Str) -> Handle;
        LLVMBuildFreeze(Handle,Handle,Str) -> Handle;
        LLVMBuildInBoundsGEP2(Handle,Handle,Handle,*mut Handle,u32,Str) -> Handle;
        LLVMBuildAdd(Handle,Handle,Handle,Str) -> Handle;
        LLVMBuildMul(Handle,Handle,Handle,Str) -> Handle;
        LLVMBuildAnd(Handle,Handle,Handle,Str) -> Handle;
        LLVMBuildOr(Handle,Handle,Handle,Str) -> Handle;
        LLVMIsASwitchInst(Handle) -> Handle;
    }

    impl Api {
        pub fn open(api: &api::Api) -> Result<Self> {
            unsafe {
                let mut info = std::mem::MaybeUninit::uninit();
                if dladdr(api.LLVMTypeOf as Handle, info.as_mut_ptr()) == 0 {
                    return Err("cannot locate rustc LLVM".into());
                }
                let handle = dlopen(info.assume_init().filename, 2 | 4); // RTLD_NOW | RTLD_NOLOAD
                if handle.is_null() {
                    return Err("cannot reopen rustc LLVM".into());
                }
                let result = Self::load(handle);
                dlclose(handle); // api::Api holds the original reference
                result
            }
        }
    }
}

#[path = "llvm/bce.rs"]
mod bce;
#[path = "llvm/loopsynth.rs"]
mod loopsynth;
#[path = "llvm/plan.rs"]
mod plan;
#[path = "llvm/rewrite.rs"]
mod rewrite;
#[path = "common/sha256.rs"]
mod sha256;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn run() -> Result<()> {
    let mut argv = env::args().skip(1);
    let mode = argv
        .next()
        .ok_or("expected compile-ll, asm-ll, disassemble-ll, rewrite-ll or bce-ll")?;
    let input = PathBuf::from(argv.next().ok_or("missing input.ll")?);
    let mut output = None;
    let mut plan = None;
    let mut opt = 3;
    let mut cpu = None;
    let mut features = None;
    let mut post_opt = None;
    let mut loopsynth = None;
    let mut cegis_vec = None;
    let codegen = matches!(mode.as_str(), "compile-ll" | "asm-ll");
    while let Some(arg) = argv.next() {
        match arg.as_str() {
            "-o" if output.is_none() => {
                output = Some(PathBuf::from(argv.next().ok_or("missing output")?))
            }
            "--plan" if matches!(mode.as_str(), "rewrite-ll" | "bce-ll") && plan.is_none() => {
                plan = Some(argv.next().ok_or("missing plan")?)
            }
            "--post-opt" | "--no-post-opt" if mode == "bce-ll" && post_opt.is_none() => {
                post_opt = Some(arg == "--post-opt");
            }
            "--loopsynth-sha256" if mode == "compile-ll" && loopsynth.is_none() => {
                loopsynth = Some(argv.next().ok_or("missing LoopSynth digest")?);
            }
            "--cegis-vec-sha256" if mode == "compile-ll" && cegis_vec.is_none() => {
                cegis_vec = Some(argv.next().ok_or("missing CEGIS vector digest")?);
            }
            "--verify" => (), // mandatory even when the flag is omitted
            "--cpu" if codegen && cpu.is_none() => {
                cpu = Some(argv.next().ok_or("missing --cpu name")?);
            }
            "--features" if codegen && features.is_none() => {
                features = Some(argv.next().ok_or("missing --features list")?);
            }
            "--opt" if codegen => {
                opt = argv.next().ok_or("missing --opt level")?.parse()?;
                if !(0..=3).contains(&opt) {
                    return Err("expected --opt 0..3".into());
                }
            }
            _ => return Err(format!("unsupported argument: {arg}").into()),
        }
    }
    let output = output.ok_or("missing -o")?;
    if output.exists() && output.canonicalize()? == input.canonicalize()? {
        return Err("choose a separate output".into());
    }
    let ir = fs::read(input)?;
    let api = api::Api::open()?;
    // LLVM 23 prints an opaque ptr for inline-asm use order, then
    // requires its function type when reading it back. Omit only these
    // non-semantic directives, never the actual asm or normal use order.
    let filtered;
    let input = if mode == "compile-ll" && ir.starts_with(b"; ModuleID") {
        let lines = ir.split_inclusive(|&c| c == b'\n');
        if lines
            .clone()
            .any(|line| line.starts_with(b"uselistorder ptr asm "))
        {
            filtered = lines
                .filter(|line| !line.starts_with(b"uselistorder ptr asm "))
                .flatten()
                .copied()
                .collect::<Vec<_>>();
            &filtered
        } else {
            &ir
        }
    } else {
        &ir
    };
    let mut module = api.parse(input)?;
    if let Some(expected) = loopsynth {
        if cpu.is_some() || features.is_some() {
            return Err("cannot override LoopSynth target features".into());
        }
        loopsynth::validate(&module, &ir, &expected, false)?;
    }
    if let Some(expected) = cegis_vec {
        if cpu.is_some() || features.is_some() {
            return Err("cannot override CEGIS target features".into());
        }
        loopsynth::validate(&module, &ir, &expected, true)?;
    }
    let rewrite = match mode.as_str() {
        "compile-ll" | "asm-ll" => false,
        "disassemble-ll" => {
            module.restore_module_id()?;
            true
        }
        "bce-ll" => {
            let data = fs::read_to_string(plan.ok_or("missing --plan")?)?;
            bce::apply(&mut module, &data, &ir, post_opt.unwrap_or(true))?;
            true
        }
        "rewrite-ll" => {
            let data = fs::read_to_string(plan.ok_or("missing --plan")?)?;
            let sites = plan::read(&data, &ir)?;
            rewrite::apply(&mut module, sites)?;
            module.verify()?;
            true
        }
        _ => {
            return Err("expected compile-ll, asm-ll, disassemble-ll, rewrite-ll or bce-ll".into())
        }
    };
    let tmp = output.with_file_name(format!(".pare-{}.tmp", std::process::id()));
    let path = CString::new(tmp.as_os_str().as_encoded_bytes())?;
    fs::File::create_new(&tmp)?;
    let write = if rewrite {
        module.print(&path)
    } else {
        module.compile(
            &path,
            opt,
            cpu.as_deref(),
            features.as_deref(),
            mode == "asm-ll",
        )
    };
    write
        .and_then(|()| Ok(fs::rename(&tmp, output)?))
        .inspect_err(|_| {
            let _ = fs::remove_file(tmp);
        })
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("pare-llvm: {e}");
            ExitCode::FAILURE
        }
    }
}

//! Native codegen and verified edge rewrites using rustc's own LLVM C ABI.
use std::{env, ffi::CString, fs, path::PathBuf, process::ExitCode};

#[path = "llvm/api.rs"]
mod api;
#[path = "llvm/plan.rs"]
mod plan;
#[path = "llvm/rewrite.rs"]
mod rewrite;
#[path = "common/sha256.rs"]
mod sha256;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn run() -> Result<()> {
    let mut argv = env::args().skip(1);
    let mode = argv.next().ok_or("expected compile-ll or rewrite-ll")?;
    let input = PathBuf::from(argv.next().ok_or("missing input.ll")?);
    let mut output = None;
    let mut plan = None;
    let mut opt = 3;
    while let Some(arg) = argv.next() {
        match arg.as_str() {
            "-o" if output.is_none() => {
                output = Some(PathBuf::from(argv.next().ok_or("missing output")?))
            }
            "--plan" if mode == "rewrite-ll" && plan.is_none() => {
                plan = Some(argv.next().ok_or("missing plan")?)
            }
            "--verify" => (), // mandatory even when the flag is omitted
            "--cpu" if mode == "compile-ll" && argv.next().as_deref() == Some("native") => (),
            "--opt" if mode == "compile-ll" => {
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
    let mut module = api.parse(&ir)?;
    let rewrite = match mode.as_str() {
        "compile-ll" => false,
        "rewrite-ll" => {
            let data = fs::read_to_string(plan.ok_or("missing --plan")?)?;
            let sites = plan::read(&data, &ir)?;
            rewrite::apply(&mut module, sites)?;
            module.verify()?;
            true
        }
        _ => return Err("expected compile-ll or rewrite-ll".into()),
    };
    let tmp = output.with_file_name(format!(".pare-{}.tmp", std::process::id()));
    let path = CString::new(tmp.as_os_str().as_encoded_bytes())?;
    fs::File::create_new(&tmp)?;
    let write = if rewrite {
        module.print(&path)
    } else {
        module.compile(&path, opt)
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

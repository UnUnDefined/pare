//! Verify, print and compile LLVM IR with rustc's own LLVM.
//!
//!     pare-llvm disassemble-ll unit.bc -o unit.ll
//!     pare-llvm compile-ll unit.ll -o unit.o [--opt 0..3] [--cpu NAME] [--features LIST]
//!                          [--loopsynth-sha256 HEX] [--cegis-vec-sha256 HEX]
//!     pare-llvm asm-ll unit.ll -o unit.s [--opt 0..3] [--cpu NAME] [--features LIST]
use std::{
    env,
    ffi::{CString, OsString},
    fs,
    io::Write,
    path::PathBuf,
    process::ExitCode,
};

#[path = "llvm/api.rs"]
mod api;
#[cfg(test)]
#[path = "common/launchers.rs"]
mod launchers;
#[path = "llvm/loopsynth.rs"]
mod loopsynth;
#[path = "common/paths.rs"]
mod paths;
#[path = "common/sha256.rs"]
mod sha256;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn text(value: OsString) -> Result<String> {
    value
        .into_string()
        .map_err(|_| "expected a UTF-8 option or value".into())
}

fn run(mut argv: impl Iterator<Item = OsString>) -> Result<()> {
    let mode = text(
        argv.next()
            .ok_or("expected compile-ll, asm-ll or disassemble-ll")?,
    )?;
    let codegen = match mode.as_str() {
        "compile-ll" | "asm-ll" => true,
        "disassemble-ll" => false,
        _ => return Err("expected compile-ll, asm-ll or disassemble-ll".into()),
    };
    let input = PathBuf::from(argv.next().ok_or("missing input.ll")?);
    let mut output = None;
    let mut opt = None;
    let mut cpu = None;
    let mut features = None;
    let mut loopsynth = None;
    let mut cegis_vec = None;
    while let Some(arg) = argv.next() {
        let arg = text(arg)?;
        match arg.as_str() {
            "-o" if output.is_none() => {
                output = Some(PathBuf::from(argv.next().ok_or("missing output")?))
            }
            "--loopsynth-sha256" if mode == "compile-ll" && loopsynth.is_none() => {
                loopsynth = Some(text(argv.next().ok_or("missing LoopSynth digest")?)?);
            }
            "--cegis-vec-sha256" if mode == "compile-ll" && cegis_vec.is_none() => {
                cegis_vec = Some(text(argv.next().ok_or("missing CEGIS vector digest")?)?);
            }
            "--verify" => (), // mandatory even when the flag is omitted
            "--cpu" if codegen && cpu.is_none() => {
                cpu = Some(text(argv.next().ok_or("missing --cpu name")?)?);
            }
            "--features" if codegen && features.is_none() => {
                features = Some(text(argv.next().ok_or("missing --features list")?)?);
            }
            "--opt" if codegen && opt.is_none() => {
                let level = text(argv.next().ok_or("missing --opt level")?)?.parse()?;
                if !(0..=3).contains(&level) {
                    return Err("expected --opt 0..3".into());
                }
                opt = Some(level);
            }
            _ => return Err(format!("unsupported argument: {arg}").into()),
        }
    }
    let output = output.ok_or("missing -o")?;
    paths::separate(&output, [input.as_path()])?;
    let output = std::path::absolute(output)?;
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
    let module = api.parse(input)?;
    for (expected, vector) in [(loopsynth, false), (cegis_vec, true)] {
        if let Some(expected) = expected {
            if cpu.is_some() || features.is_some() {
                return Err("cannot override the target features of verified leaf calls".into());
            }
            loopsynth::validate(&module, &ir, &expected, vector)?;
        }
    }
    let tmp = output.with_file_name(format!(".pare-{}.tmp", std::process::id()));
    let path = CString::new(tmp.as_os_str().as_encoded_bytes())?;
    fs::File::create_new(&tmp)?;
    let write = if codegen {
        module.compile(
            &path,
            opt.unwrap_or(3),
            cpu.as_deref(),
            features.as_deref(),
            mode == "asm-ll",
        )
    } else {
        module
            .restore_module_id()
            .and_then(|()| module.print(&path))
    };
    write
        .and_then(|()| Ok(fs::rename(&tmp, output)?))
        .inspect_err(|_| {
            let _ = fs::remove_file(tmp);
        })
}

fn main() -> ExitCode {
    match run(env::args_os().skip(1)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            let _ = writeln!(std::io::stderr(), "pare-llvm: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::ffi::OsStringExt;

    #[test]
    fn invalid_options_and_output_paths_are_errors() {
        for args in [
            "compile-ll missing -o out --opt 0 --opt 3",
            "compile-ll missing -o out --opt 4",
            "disassemble-ll missing -o /",
            "asm-ll Cargo.toml -o Cargo.toml",
            "compile-ll input -o",
        ] {
            assert!(run(args.split_whitespace().map(OsString::from)).is_err());
        }
        let bad = OsString::from_vec(vec![0xff]);
        assert!(run([bad.clone()].into_iter()).is_err());
        let err =
            run(["compile-ll".into(), bad, "-o".into(), "out".into()].into_iter()).unwrap_err();
        assert!(err.is::<std::io::Error>());
    }
}

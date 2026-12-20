//! In-tree Cargo entry point for `cargo pare` (Proof-Guided Work-Eliminating Compiler).
//!
//! Zero-overhead dispatch:
//! - `cargo pare fast ...` invokes the native Rust `pare-fast` binary directly (< 1 ms, zero Python!).
//! - Cold synthesis/ablation/audit subcommands (`find`, `derive`, `measure`, `emit`, `audit`, `certs`)
//!   dispatch to `tools/pare_cli.py`.
use std::{
    env,
    ffi::OsString,
    path::PathBuf,
    process::{Command, ExitCode},
};

fn find_pare_fast() -> Option<PathBuf> {
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join(if cfg!(windows) {
                "pare-fast.exe"
            } else {
                "pare-fast"
            });
            if sibling.is_file() {
                return Some(sibling);
            }
        }
    }
    let release = PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/target/release/pare-fast"
    ));
    if release.is_file() {
        return Some(release);
    }
    let debug = PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/target/debug/pare-fast"
    ));
    if debug.is_file() {
        return Some(debug);
    }
    None
}

fn main() -> std::io::Result<ExitCode> {
    let mut args: Vec<OsString> = env::args_os().skip(1).collect();
    if args.first().is_some_and(|a| a == "pare") {
        args.remove(0);
    }
    if args.first().is_some_and(|a| a == "fast") {
        if let Some(fast_bin) = find_pare_fast() {
            let status = Command::new(fast_bin).args(&args[1..]).status()?;
            return Ok(ExitCode::from(status.code().unwrap_or(1) as u8));
        }
    }
    let python = env::var_os("PARE_PYTHON").unwrap_or_else(|| "python3".into());
    let status = Command::new(python)
        .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/tools/pare_cli.py"))
        .args(args)
        .status()?;
    Ok(ExitCode::from(status.code().unwrap_or(1) as u8))
}

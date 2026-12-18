//! In-tree Cargo entry point. Python builds and audits a separate native driver.
use std::{env, process::Command, process::ExitCode};

fn main() -> std::io::Result<ExitCode> {
    let mut args = env::args_os().skip(1).peekable();
    if args.peek().is_some_and(|a| a == "simd-optimize") {
        args.next();
    }
    let status = Command::new("python3")
        .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/tools/optimize.py"))
        .args(args)
        .status()?;
    Ok(ExitCode::from(status.code().unwrap_or(1) as u8))
}

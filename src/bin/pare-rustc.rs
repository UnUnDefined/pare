//! Cargo RUSTC_WRAPPER. Keep probes and unrelated compilations on the exec path.
use std::env;
use std::ffi::{OsStr, OsString};
use std::path::PathBuf;
use std::process::Command;

fn options<'a>(args: &'a [OsString], key: &'a str) -> impl Iterator<Item = &'a str> {
    args.iter().enumerate().filter_map(move |(i, arg)| {
        if arg == key {
            args.get(i + 1)?.to_str()
        } else {
            arg.to_str()?.strip_prefix(key)?.strip_prefix('=')
        }
    })
}

fn option<'a>(args: &'a [OsString], key: &'a str) -> Option<&'a str> {
    options(args, key).next()
}

// Cargo passes -Clinker-plugin-lto to *libraries* for rustc-managed LTO.
// Preserve those archives even in strict mode. Only a final plugin link
// would delegate code generation to an external linker.
fn preserve_bitcode(args: &[OsString]) -> bool {
    let (mut lto, mut plugin, mut bitcode) = (false, false, false);
    let mut args = args.iter().filter_map(|a| a.to_str());
    while let Some(arg) = args.next() {
        let flag = match arg {
            "-C" | "--codegen" => args.next(),
            _ => arg
                .strip_prefix("-C")
                .or_else(|| arg.strip_prefix("--codegen=")),
        };
        let Some(flag) = flag else { continue };
        let (key, value) = flag.split_once('=').unwrap_or((flag, "yes"));
        let enabled = !matches!(value, "no" | "off" | "false" | "n");
        // rustc takes the last setting of each independent option.
        match key {
            "lto" => lto = enabled,
            "linker-plugin-lto" | "linker_plugin_lto" => plugin = enabled,
            "embed-bitcode" | "embed_bitcode" => bitcode = enabled,
            _ => {}
        }
    }
    lto || plugin || bitcode
}

// The switches supply defaults. Keep explicit opt-outs and legacy modes,
// and never mutate process-global state (including in parallel tests).
fn settings(enable: Option<&OsStr>, mode: Option<&OsStr>, automatic: bool) -> (bool, bool) {
    (
        enable.map_or(automatic, |v| v == "1"),
        mode.map_or(automatic, |v| v == "ir"),
    )
}

fn configuration_with(get: impl Fn(&str) -> Option<OsString>) -> (bool, bool) {
    settings(
        get("PARE_ENABLE").as_deref(),
        get("PARE_MODE").as_deref(),
        [
            "PARE_AUTO",
            "PARE_MATHSYNTH",
            "PARE_CODEC_OPT",
            "PARE_BITPACK",
            "PARE_PIXEL_MATH",
        ]
        .iter()
        .any(|key| get(key).as_deref() == Some("1".as_ref())),
    )
}

fn configuration() -> (bool, bool) {
    configuration_with(|key| env::var_os(key))
}

fn eligible(args: &[OsString], ir: bool) -> bool {
    let doctest = args.last().is_some_and(|a| a == "-")
        && args.iter().any(|a| a.as_encoded_bytes().starts_with(b"@"));
    let name = option(args, "--crate-name").unwrap_or(if doctest { "rust_out" } else { "" });
    let mut emits = options(args, "--emit").peekable();
    if name.starts_with("build_script_")
        || args.iter().any(|a| {
            matches!(a.to_str(), Some("-vV" | "-V" | "--version" | "--print"))
                || a.as_encoded_bytes().starts_with(b"--print=")
        })
        || option(args, "--target").is_some_and(|t| t != "x86_64-unknown-linux-gnu")
        || emits.peek().is_some()
            && !emits.any(|e| e.split(',').any(|x| x == "link" || x.starts_with("link=")))
        || options(args, "--crate-type").any(|kinds| kinds.split(',').any(|k| k == "proc-macro"))
    {
        return false;
    }
    let kind = option(args, "--crate-type").unwrap_or("bin");
    if ir {
        // The link may consume a rewritten transitive dependency, even
        // when the consumer itself is outside PARE_CRATES.
        if kind == "bin" || args.iter().any(|a| a == "--test") {
            return true;
        }
        if !matches!(kind, "lib" | "rlib") || preserve_bitcode(args) {
            return false;
        }
        return env::var("PARE_CRATES").map_or(true, |crates| {
            crates
                .split(',')
                .any(|c| c.trim().replace('-', "_") == name)
        });
    }
    if let Ok(crates) = env::var("PARE_CRATES") {
        if !crates
            .split(',')
            .any(|c| c.trim().replace('-', "_") == name)
        {
            return false;
        }
    }
    let auto = env::var_os("PARE_AUTO").as_deref() == Some("1".as_ref());
    let known = auto || matches!(name, "bstr" | "png" | "bio");
    if kind != "bin" && !args.iter().any(|a| a == "--test") {
        return known && matches!(kind, "lib" | "rlib");
    }
    // Harness-free benches can omit --crate-type entirely.
    if let Some(path) = env::var_os("PARE_PLAN") {
        // Negative filter only. The generator parses the actual JSON and
        // validates all entries. Never skip unreadable plans or JSON escapes.
        return std::fs::read_to_string(path).map_or(true, |s| {
            s.contains('\\') || !s.contains("\"crates\"") || s.contains(&format!("\"{name}\""))
        });
    }
    auto || doctest
        || args.iter().any(|a| {
            let s = a.to_str().unwrap_or_default();
            let dep = s.strip_prefix("--extern=").unwrap_or(s);
            matches!(dep.split_once('='), Some(("bstr" | "png" | "bio", _)))
        })
}

fn main() {
    let mut args = env::args_os().skip(1);
    let compiler = args.next().expect("usage: pare-rustc RUSTC [ARGS...]");
    let args = args.collect::<Vec<_>>();
    let (enabled, ir) = configuration();
    let mut cmd =
        if cfg!(all(target_os = "linux", target_arch = "x86_64")) && enabled && eligible(&args, ir)
        {
            let root = env::var_os("PARE_ROOT")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")));
            let python = env::var_os("PARE_PYTHON").unwrap_or_else(|| "python3".into());
            let mut cmd = Command::new(python);
            let driver = if ir {
                cmd.env(
                    "PARE_BIN_DIR",
                    env::current_exe().unwrap().parent().unwrap(),
                );
                "tools/pare_llvm_driver.py"
            } else {
                "tools/pare_wrap_gen.py"
            };
            cmd.arg(root.join(driver)).arg(compiler);
            cmd
        } else {
            Command::new(compiler)
        };
    cmd.args(args);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        panic!("could not exec compiler: {}", cmd.exec());
    }
    #[cfg(not(unix))]
    std::process::exit(cmd.status().expect("run rustc").code().unwrap_or(1));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn selected(cmd: &str) -> bool {
        eligible(
            &cmd.split_whitespace()
                .map(OsString::from)
                .collect::<Vec<_>>(),
            configuration().1,
        )
    }

    #[test]
    fn auto_defaults_and_overrides() {
        assert_eq!(settings(None, None, true), (true, true));
        assert_eq!(settings(None, None, false), (false, false));
        assert_eq!(settings(Some("0".as_ref()), None, true), (false, true));
        assert_eq!(settings(None, Some("wrap".as_ref()), true), (true, false));
        assert_eq!(
            settings(Some("1".as_ref()), Some("ir".as_ref()), false),
            (true, true)
        );
    }

    #[test]
    fn codec_opt_defaults_and_overrides() {
        let config = |flags: &[(&str, &str)]| {
            configuration_with(|key| flags.iter().find(|(k, _)| *k == key).map(|(_, v)| v.into()))
        };
        assert_eq!(config(&[("PARE_CODEC_OPT", "1")]), (true, true));
        assert_eq!(config(&[("PARE_CODEC_OPT", "0")]), (false, false));
        for (key, value, expected) in [
            ("PARE_AUTO", "1", (true, true)),
            ("PARE_ENABLE", "0", (false, true)),
            ("PARE_MODE", "wrap", (true, false)),
        ] {
            let codec = if key == "PARE_AUTO" { "0" } else { "1" };
            assert_eq!(config(&[("PARE_CODEC_OPT", codec), (key, value)]), expected);
        }
    }

    #[test]
    fn probes_and_non_links() {
        for cmd in [
            "-vV",
            "--crate-name bstr --print=cfg",
            "--crate-name bstr --emit=dep-info,metadata",
            "--crate-name build_script_build --extern bstr=lib.rlib",
            "--crate-name bstr --crate-type=proc-macro",
            "--crate-name bstr --target wasm32-wasip1",
            "--crate-name dependency --crate-type=lib,proc-macro --test",
            "--crate-name dependency --crate-type lib --crate-type proc-macro --test",
        ] {
            assert!(!selected(cmd), "{cmd}");
        }
    }

    #[test]
    fn arbitrary_library() {
        if env::var_os("PARE_CRATES").is_none() {
            assert_eq!(
                selected("--crate-name dependency --crate-type lib --emit=metadata --emit link"),
                configuration().1 || env::var("PARE_AUTO").as_deref() == Ok("1")
            );
        }
    }

    #[test]
    fn native_links() {
        if env::var_os("PARE_CRATES").is_none() {
            for cmd in [
                "--crate-name=bstr --crate-type=lib --emit=link",
                "--crate-name consumer --test --extern=bstr=lib.rlib",
                "--crate-name=consumer --crate-type=bin --extern bstr=lib.rlib",
                "--crate-name consumer --cfg test --emit=dep-info,link --extern png=lib.rlib",
            ] {
                assert!(selected(cmd), "{cmd}");
            }
        }
    }
}

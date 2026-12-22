//! Cargo RUSTC_WRAPPER. Hands the compilations Pare can improve to
//! tools/pare_llvm_driver.py, and execs the compiler directly for the rest.
use std::env;
use std::ffi::OsString;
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

const SWITCHES: [&str; 7] = [
    "PARE_AUTO",
    "PARE_CEGIS_VEC",
    "PARE_LOOPSYNTH",
    "PARE_MATHSYNTH",
    "PARE_CODEC_OPT",
    "PARE_INLINE_VEC",
    "PARE_X86OPT",
];

// Any pass switch turns the wrapper on. PARE_ENABLE overrides them either way.
fn enabled(get: impl Fn(&str) -> Option<OsString>) -> bool {
    match get("PARE_ENABLE") {
        Some(value) => value == "1",
        None => SWITCHES
            .iter()
            .any(|key| get(key).is_some_and(|value| value == "1")),
    }
}

fn eligible(args: &[OsString], crates: Option<&str>) -> bool {
    let name = option(args, "--crate-name").unwrap_or_default();
    let mut emits = options(args, "--emit").peekable();
    if name.starts_with("build_script_")
        || args.iter().any(|a| {
            matches!(a.to_str(), Some("-vV" | "-V" | "--version" | "--print"))
                || a.as_encoded_bytes().starts_with(b"--print=")
                // An argument file hides the crate, its outputs and its flags.
                || a.as_encoded_bytes().starts_with(b"@")
        })
        || option(args, "--target").is_some_and(|t| t != "x86_64-unknown-linux-gnu")
        || emits.peek().is_some()
            && !emits.any(|e| e.split(',').any(|x| x == "link" || x.starts_with("link=")))
        || options(args, "--crate-type").any(|kinds| kinds.split(',').any(|k| k == "proc-macro"))
    {
        return false;
    }
    // The link may consume a rewritten transitive dependency, even
    // when the consumer itself is outside PARE_CRATES.
    let kind = option(args, "--crate-type").unwrap_or("bin");
    if kind == "bin" || args.iter().any(|a| a == "--test") {
        return true;
    }
    matches!(kind, "lib" | "rlib")
        && !preserve_bitcode(args)
        && crates.is_none_or(|list| list.split(',').any(|c| c.trim().replace('-', "_") == name))
}

fn main() {
    let mut args = env::args_os().skip(1);
    let compiler = args.next().expect("usage: pare-rustc RUSTC [ARGS...]");
    let args = args.collect::<Vec<_>>();
    let supported = cfg!(all(target_os = "linux", target_arch = "x86_64"));
    let crates = env::var("PARE_CRATES").ok();
    let mut cmd =
        if supported && enabled(|key| env::var_os(key)) && eligible(&args, crates.as_deref()) {
            let root = env::var_os("PARE_ROOT")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")));
            let python = env::var_os("PARE_PYTHON").unwrap_or_else(|| "python3".into());
            let mut cmd = Command::new(python);
            cmd.env(
                "PARE_BIN_DIR",
                env::current_exe().unwrap().parent().unwrap(),
            );
            cmd.arg(root.join("tools/pare_llvm_driver.py"))
                .arg(compiler);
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

    fn selected(cmd: &str, crates: Option<&str>) -> bool {
        let args = cmd
            .split_whitespace()
            .map(OsString::from)
            .collect::<Vec<_>>();
        eligible(&args, crates)
    }

    #[test]
    fn switches_and_overrides() {
        let config = |flags: &[(&str, &str)]| {
            enabled(|key| flags.iter().find(|(k, _)| *k == key).map(|(_, v)| v.into()))
        };
        assert!(!config(&[]));
        for key in SWITCHES {
            assert!(config(&[(key, "1")]), "{key}");
            assert!(!config(&[(key, "0")]), "{key}");
            assert!(!config(&[(key, "1"), ("PARE_ENABLE", "0")]), "{key}");
        }
        assert!(config(&[("PARE_ENABLE", "1")]));
        assert!(config(&[("PARE_AUTO", "1"), ("PARE_CODEC_OPT", "0")]));
    }

    #[test]
    fn probes_and_non_links() {
        for cmd in [
            "-vV",
            "--crate-name app --print=cfg",
            "--crate-name app --emit=dep-info,metadata",
            "--crate-name build_script_build --extern dep=lib.rlib",
            "--crate-name app --crate-type=proc-macro",
            "--crate-name app --target wasm32-wasip1",
            "--crate-name dependency --crate-type=lib,proc-macro --test",
            "--crate-name dependency --crate-type lib --crate-type proc-macro --test",
            "--crate-name dependency --crate-type cdylib",
            "@arguments",
            "@arguments -",
        ] {
            assert!(!selected(cmd, None), "{cmd}");
        }
    }

    #[test]
    fn native_links() {
        for cmd in [
            "--crate-name dependency --crate-type lib --emit=metadata --emit link",
            "--crate-name=dependency --crate-type=rlib --emit=link",
            "--crate-name consumer --test --extern=dep=lib.rlib",
            "--crate-name=consumer --crate-type=bin --extern dep=lib.rlib",
            "--crate-name consumer --cfg test --emit=dep-info,link --extern dep=lib.rlib",
        ] {
            assert!(selected(cmd, None), "{cmd}");
        }
    }

    #[test]
    fn crate_list_filters_libraries_only() {
        let lib = "--crate-name my_dep --crate-type lib --emit=link";
        assert!(selected(lib, Some("other, my-dep")));
        assert!(!selected(lib, Some("other")));
        assert!(selected("--crate-name app --emit=link", Some("other")));
    }

    #[test]
    fn libraries_kept_for_lto() {
        let lib = "--crate-name dep --crate-type lib --emit=link";
        for flag in ["-Clto=thin", "-C linker-plugin-lto", "-Cembed-bitcode=yes"] {
            assert!(!selected(&format!("{lib} {flag}"), None), "{flag}");
        }
        assert!(selected(&format!("{lib} -Clto=fat -Clto=off"), None));
        assert!(selected(&format!("{lib} -Cembed-bitcode=no"), None));
    }
}

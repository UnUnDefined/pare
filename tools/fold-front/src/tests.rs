use super::*;

fn parse(source: &str) -> Value {
    scan(&syn::parse_file(source).unwrap())
}

fn reject(source: &str) {
    let got = parse(source);
    assert_eq!(got["functions"], json!([]), "{source}");
    assert!(!got["rejected"].as_array().unwrap().is_empty());
}

const BALANCE: &str = r#"
    /// The accumulator is a value argument, not a borrow.
    pub fn remaining(floor: u32, charges: &[u32], start: u32) -> u32 {
        let mut balance: u32 = start;
        for &charge in charges {
            let next = balance.saturating_sub(charge);
            balance = next.max(floor);
        }
        balance
    }
"#;

#[test]
fn preserves_parameter_roles_and_effect_free_lets() {
    let got = parse(BALANCE);
    assert_eq!(got["rejected"], json!([]));
    let f = &got["functions"][0];
    assert_eq!(f["name"], "remaining");
    assert_eq!(
        f["params"],
        json!([
            {"name":"floor","ty":"u32"},{"name":"charges","ty":"&[u32]"},
            {"name":"start","ty":"u32"}
        ])
    );
    assert_eq!(f["slice"], "charges");
    assert_eq!(f["init"], "start");
    assert_eq!(f["invariant"], "floor");
    assert_eq!(f["step"], json!(["max", ["sat_sub", "acc", "elem"], "k"]));
    assert_eq!(parse(f["source"].as_str().unwrap()), got);
}

#[test]
fn different_iterations_same_step() {
    for (head, read) in [
        ("&x in xs", "x"),
        ("&x in xs.iter()", "x"),
        ("x in xs", "*x"),
        ("x in xs.iter()", "*x"),
        ("x in xs.iter().copied()", "x"),
        ("i in 0..xs.len()", "xs[i]"),
    ] {
        let src = format!(
            "pub fn f(xs:&[u32])->u32 {{
            let mut a = 0xffff_ffffu32;
            for {head} {{ a &= ({read}).wrapping_add(0b11); }}
            return a;
        }}"
        );
        let got = parse(&src);
        let f = &got["functions"][0];
        assert_eq!(f["invariant"], Value::Null);
        assert_eq!(f["init"], u32::MAX);
        assert_eq!(f["step"], json!(["and", "acc", ["add", "elem", 3]]));
    }
}

#[test]
fn canonical_names_never_capture_input_names() {
    let got = parse(
        "pub fn f(k: &[u32], acc: u32)->u32{
        let mut elem = u32::MAX;
        for &item in k { elem = item.wrapping_sub(elem) ^ acc; }
        elem
    }",
    );
    let f = &got["functions"][0];
    assert_eq!(f["slice"], "k");
    assert_eq!(f["invariant"], "acc");
    assert_eq!(f["init"], u32::MAX);
    assert_eq!(f["step"], json!(["xor", ["sub", "elem", "acc"], "k"]));
}

#[test]
fn rejects_spoofing_and_attributes() {
    for prefix in [
        "use other::u32;",
        "type u32 = i32;",
        "mod other;",
        "#![no_implicit_prelude]",
        "macro_rules! other { () => {} }",
        "#[cfg(any())]",
        "#[rewrite]",
    ] {
        reject(&format!("{prefix}\n{BALANCE}"));
    }
    reject(&BALANCE.replace("balance = next", "#[cfg(any())] balance = next"));
    reject(&format!("{BALANCE}\n{BALANCE}"));
}

#[test]
fn rejects_mutations_and_unsupported_arithmetic() {
    for body in [
        "let s = x; s ^= x;",
        "let x = 0; s |= x;",
        "let mut v = x; s ^= v;",
        "s ^= x; s ^= x;",
        "s = x + s;",
        "s = x / s;",
        "s = x >> s;",
        "s = x ^ (s as u32);",
        "s = x ^ 4294967296;",
        "s = s.wrapping_add(2i32);",
        "if x == 1 {break;} s ^= x;",
        "s = call(x);",
        "check!(x); s ^= x;",
        "s = s.wrapping_add(xs[0]);",
        "s = { log(); x };",
    ] {
        reject(&format!(
            "pub fn f(xs:&[u32])->u32 {{
            let mut s=0u32; for &x in xs {{ {body} }} s
        }}"
        ));
    }
}

#[test]
fn rejects_bad_accesses_and_results() {
    for (head, read) in [
        ("i in 1..xs.len()", "xs[i]"),
        ("i in 0..=xs.len()", "xs[i]"),
        ("i in 0..xs.len()", "xs[i+1]"),
        ("i in 0..xs.len()", "xs[0]"),
        ("x in xs.iter().skip(1)", "*x"),
        ("x in xs.iter().rev()", "*x"),
        ("x in xs", "x"),
        ("&s in xs", "s"),
    ] {
        reject(&format!(
            "pub fn f(xs:&[u32])->u32 {{
            let mut s=0u32; for {head} {{ s ^= {read}; }} s
        }}"
        ));
    }
    reject(&BALANCE.replace("balance\n    }", "floor\n    }"));
    reject(&BALANCE.replace("&[u32]", "&mut [u32]"));
}

#[test]
fn bounds_expansion_of_shared_subexpressions() {
    let mut lets = String::from("let x0 = x;");
    for i in 0..15 {
        lets.push_str(&format!("let x{}=x{i}^x{i};", i + 1));
    }
    reject(&format!(
        "pub fn f(xs:&[u32])->u32 {{
        let mut s=0u32; for &x in xs {{ {lets} s ^= x15; }} s
    }}"
    ));
}

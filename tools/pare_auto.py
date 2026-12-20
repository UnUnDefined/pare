"""Whole-function guard for pare-ir findings on optimized x86-64 Rust IR.

Compile semantic witnesses with the same compiler. Compare every instruction,
operand, CFG edge and return modulo local renaming and advisory metadata.
A local recurrence alone cannot justify substituting a public entry point.
"""
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASCII = "bytes:find_first_non_ascii"
HAM = "bytes:hamming_u8"
COUNT = "bytes:count_byte"
DELIM = "bytes:find_first_delim"
SCAN = "scan:prefix_add_u8_s"
SUM = "scan:prefix_sum_u32"
REV = "lut:iupac_revcomp_u8"
DNA = "lut:dna_revcomp"
REVERSE = "lut:byte_table_revmap"
TABLES = {
    REV: bytes.maketrans(b"AGCTYRWSKMDVHBNagctyrwskmdvhbn", b"TCGARYWSMKHBDVNtcgarywsmkhbdvn"),
    DNA: bytes.maketrans(b"ACGTUMRWSYKVHDBNacgtumrwsykvhdbn", b"TGCAAKYWSRMBDHVNTGCAAKYWSRMBDHVN"),
}
# Input types in certificate order. The Rust ABI of a slice is handled
# separately from the leaf ABI. In particular, Hamming takes two lengths.
INPUTS = {
    ASCII: ["*const u8", "usize"],
    HAM: ["*const u8", "*const u8", "usize"],
    COUNT: ["*const u8", "usize", "u8"],
    **{DELIM + str(n): ["*const u8", "usize"] + ["u8"] * n for n in (3, 4)},
    **{SCAN + str(n): ["*mut u8", "usize"] for n in range(1, 5)},
    SUM: ["*mut u32", "usize"],
    REV: ["*const u8", "*mut u8", "usize"],
    DNA: ["*mut u8", "*const u8", "usize"],
}
SYMBOL = r"[A-Za-z_][A-Za-z_0-9]*"
LOCAL = r"[-a-zA-Z$._0-9]+"
DEF = re.compile(rf"^define ([^@\n]+)@({SYMBOL})\((.*)\) (?:unnamed_addr )?[^\n]*\{{$", re.M)
TABLE = re.compile(rf'^(@{LOCAL}) = (?:private|internal) (?:unnamed_addr )?constant \[256 x i8\] c"([^"\n]*)", align \d+(?:, !guid !\d+)?$', re.M)


def templates(keys, constants):
    """Generate small reference implementations independent of target names."""
    for key in sorted(keys):
        if key == ASCII:
            yield key, "slice", "(s:&[u8])->usize", "s.iter().position(|&v|v>=128).unwrap_or(s.len())"
            yield key, "slice", "(s:&[u8])->usize", "for i in 0..s.len(){if s[i]>=128{return i}} s.len()"
            yield key, "raw", "(p:*const u8,n:usize)->usize", "for i in 0..n{if *p.add(i)>=128{return i}} n"
        elif key == HAM:
            for expr in ("map(|(a,b)|(a!=b) as usize).sum()", "filter(|(a,b)|a!=b).count()"):
                yield key, "zip", "(a:&[u8],b:&[u8])->usize", "a.iter().zip(b)." + expr
            yield key, "raw", "(a:*const u8,b:*const u8,n:usize)->usize", (
                "let mut c=0; for i in 0..n{c+=(*a.add(i)!=*b.add(i)) as usize} c")
        elif key == COUNT:
            yield key, "slice", "(s:&[u8],k:u8)->usize", "s.iter().filter(|&&x|x==k).count()"
            yield key, "raw", "(p:*const u8,n:usize,k:u8)->usize", (
                "let mut c=0; for i in 0..n{c+=(*p.add(i)==k) as usize} c")
        elif key.startswith(DELIM):
            args = [f"k{i}" for i in range(int(key[-1]))]
            params = ",".join(k + ":u8" for k in args)
            expr = "||".join("v==" + k for k in args)
            yield key, "slice", f"(s:&[u8],{params})->usize", f"s.iter().position(|&v|{expr}).unwrap_or(s.len())"
            yield key, "raw", f"(p:*const u8,n:usize,{params})->usize", (
                f"for i in 0..n{{let v=*p.add(i); if {expr}{{return i}}}} n")
            for values in sorted(constants.get(key, set())):
                expr = "||".join(f"v=={v}" for v in values)
                yield key, values, "(s:&[u8])->usize", f"s.iter().position(|&v|{expr}).unwrap_or(s.len())"
        elif key == SUM or key.startswith(SCAN):
            ty = "u32" if key == SUM else "u8"
            d = 1 if key == SUM else int(key[-1])
            sig = f"(s:&mut [{ty}])"
            if d == 1:
                yield key, "slice", sig, f"let mut z=0{ty}; for v in s{{z=z.wrapping_add(*v);*v=z}}"
            yield key, "slice", sig, f"for i in {d}..s.len(){{s[i]=s[i].wrapping_add(s[i-{d}])}}"
            yield key, "raw", f"(p:*mut {ty},n:usize)", (
                f"for i in {d}..n{{*p.add(i)=(*p.add(i)).wrapping_add(*p.add(i-{d}))}}")
            if ty == "u8":
                yield key, "chunks", sig, (
                    f"let mut z=[0u8;{d}];for v in s.chunks_exact_mut({d}){{for i in 0..{d}{{"
                    "z[i]=z[i].wrapping_add(v[i]);v[i]=z[i];}}")
        elif key in TABLES:
            table = "static T:[u8;256]=" + str(list(TABLES[key])) + ";"
            yield key, "reverse", "(s:&[u8],d:&mut[u8])", (
                table + "for (a,b) in s.iter().rev().zip(d){*b=T[*a as usize]}")
            yield key, "raw", "(p:*const u8,q:*mut u8,n:usize)", (
                table + "for i in 0..n{*q.add(i)=T[*p.add(n-1-i) as usize]}")


def functions(ir, wanted=None):
    tables = {}
    for name, literal in TABLE.findall(ir):
        raw = re.sub(r"\\([\da-fA-F]{2}|\\)", lambda m: "\\" if m[1] == "\\" else chr(int(m[1], 16)), literal)
        if len(raw) == 256 and all(ord(c) < 256 for c in raw):
            for key, data in TABLES.items():
                if raw.encode("latin1") == data:
                    tables[name] = key
    for m in DEF.finditer(ir):
        prefix, symbol, params = m.groups()
        if wanted is not None and symbol not in wanted:
            continue
        # Accept only ordinary strong definitions. No custom calling
        # convention, indirect result or hidden ABI parameters.
        if not re.fullmatch(r"(?:noundef )?(?:range\(i64 [^()]+\) )?(?:i64|void) ", prefix):
            continue
        end = ir.find("\n}", m.end())
        if end < 0 or end - m.end() > 128_000:
            continue
        body = ir[m.end():end]
        body = re.sub(r";[^\n]*|, ![\w.]+ !\d+| #[0-9]+(?=[,\n]|$)", "", body)
        globals_ = set(re.findall(rf"@{LOCAL}", body))
        if any(g not in tables and not g.startswith("@llvm.") for g in globals_):
            continue
        body = re.sub(rf"@{LOCAL}", lambda x: "@" + tables[x[0]] if x[0] in tables else x[0], body)
        # Number formal parameters first, then both labels and SSA values
        # in first-use order. Preserve the association of every use to its def.
        body = re.sub(rf"^({LOCAL}):", r"%\1:", body, flags=re.M)
        ids = {}
        canonical = re.sub(rf"%{LOCAL}", lambda x: "%" + str(ids.setdefault(x[0], len(ids))),
                           prefix + "(" + params + ") " + body)
        yield symbol, " ".join(canonical.split())


def discover(path, certs, rustc="rustc", flags=()):
    report = json.loads(subprocess.check_output([ROOT / "target/release/pare-ir", path, "--json"]))
    candidates, constants = {}, {}
    for f in report["findings"]:
        key = f["recommended_cert"]
        for k in TABLES if key == REVERSE else [key]:
            if k not in INPUTS or k not in certs:
                continue
            candidates.setdefault(f["symbol"], set()).add(k)
            if k.startswith(DELIM):
                values = f["details"].get("keys", [])
                if len(values) == int(k[-1]) and all(re.fullmatch(r"-?\d+", x) for x in values):
                    constants.setdefault(k, set()).add(tuple(int(v) % 256 for v in values))
    if not candidates:
        return []
    ir = Path(path).read_text()
    if 'target triple = "x86_64-unknown-linux-gnu"' not in ir[:4096]:
        return []
    bodies = dict(functions(ir, candidates))
    if not bodies:
        return []
    recipes = list(templates(set.union(*(candidates[s] for s in bodies)), constants))
    source = "\n".join(f"#[inline(never)] #[no_mangle] pub unsafe fn w{i}{sig}{{{body}}}"
                       for i, (_, _, sig, body) in enumerate(recipes))
    args = [rustc, "--crate-type=lib", "--crate-name=pare_witness", "--edition=2021", "-O",
            *flags, "--emit=llvm-ir", "-o", "-", "-"]
    witnesses = subprocess.check_output(args, input=source.encode(), close_fds=False).decode()
    catalog = {body: recipes[int(name[1:])][:2] for name, body in functions(witnesses)
               if re.fullmatch(r"w\d+", name)}
    entries = []
    for symbol, body in bodies.items():
        if body not in catalog:
            continue
        key, kind = catalog[body]
        if key not in candidates[symbol]:
            continue
        entry = dict(adapter="auto", symbol=symbol, shape=kind, threshold=32 if key == ASCII else 128,
                     certificates={key: certs[key]["bytes_sha256"]})
        if isinstance(kind, tuple):
            entry.update(shape="fixed", needles=list(kind))
        entries.append(entry)
    return entries


def validate(entry):
    sym = entry["symbol"]
    key, = entry["certificates"]
    kind = entry["shape"]
    allowed = {"raw", "slice"}
    if key in TABLES:
        allowed = {"reverse", "raw"}
    elif key == HAM:
        allowed = {"zip", "raw"}
    elif key.startswith(SCAN):
        allowed.add("chunks")
    elif key.startswith(DELIM):
        allowed.add("fixed")
    if (key not in INPUTS or kind not in allowed or not re.fullmatch(SYMBOL, sym)
            or type(entry["threshold"]) is not int or not 32 <= entry["threshold"] < 2**63):
        raise ValueError(f"invalid auto entry for {sym}")
    needles = entry.get("needles", [])
    if (len(needles) != (int(key[-1]) if kind == "fixed" else 0)
            or any(type(v) is not int or not 0 <= v < 256 for v in needles)):
        raise ValueError("invalid delimiters")
    return key


def adapter(entry, leaf, i):
    key = validate(entry)
    kind = entry["shape"]
    sym = entry["symbol"]
    types = INPUTS[key]
    ret = "usize" if key.startswith("bytes:") else "()"
    prelude = ""
    guard = ['std::is_x86_feature_detected!("avx2")']
    if key in (COUNT, HAM):
        guard.append('std::is_x86_feature_detected!("popcnt")')
    if key == ASCII or key.startswith(DELIM):
        guard.append('std::is_x86_feature_detected!("bmi1")')
    if kind == "zip":
        types = ["*const u8", "usize", "*const u8", "usize"]
        fast = "a0,a2,n"
        prelude = "let n = a1.min(a3);"
    elif key in TABLES:
        types = ["*const u8", "*mut u8", "usize"]
        dst = "a1"
        if kind == "reverse":
            types = ["*const u8", "usize", "*mut u8", "usize"]
            dst = "a2"
            guard.append("a1 == a3")
        prelude = "let n = " + ("a1;" if kind == "reverse" else "a2;")
        # Raw pointers can overlap. Keep the original iteration order there.
        guard.append(f"(a0 as usize).abs_diff({dst} as usize) >= n")
        fast = f"a0,{dst},n" if key == REV else f"{dst},a0,n"
    else:
        if kind == "fixed":
            types = types[:2]
        fast = ",".join([*(f"a{j}" for j in range(len(types))), *map(str, entry.get("needles", []))])
        prelude = "let n = " + ("a2;" if key == HAM else "a1;")
        if kind == "chunks":
            guard.append(f"n % {key[-1]} == 0")
    guard.append(f"n >= {entry['threshold']} && n <= isize::MAX as usize")
    args = ",".join(f"a{j}:{t}" for j, t in enumerate(types))
    actual = ",".join(f"a{j}" for j in range(len(types)))
    return f"""
unsafe extern "Rust" {{
    #[link_name = "__real_{sym}"] fn real{i}({args}) -> {ret};
}}
#[unsafe(export_name = "__wrap_{sym}")]
pub unsafe fn wrap{i}({args}) -> {ret} {{
    {prelude}
    if {" && ".join(guard)} {{ return {leaf}({fast}); }}
    real{i}({actual})
}}
"""

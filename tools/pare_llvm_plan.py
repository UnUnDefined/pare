"""Authorize loop regions by matching complete compiled semantic witnesses.

pare-ir is a candidate filter. Compare all paths starting at the entry test
up to the common exit, including unrolled bodies, vector paths, tails, PHIs
and operand sharing. No crate, linkage, function or block name is a pin.
"""
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

from pare_auto import ASCII, HAM, SCAN, DEF, LOCAL
from pare_wrap_gen import digest

VALUE = "%" + LOCAL
LABEL = re.compile(rf"^({LOCAL}):", re.M)
EDGE = re.compile(rf"label %({LOCAL})")
TEST = re.compile(rf"br i1 {VALUE}, label %({LOCAL}), label %({LOCAL})$")
KEYS = {ASCII, HAM, *(SCAN + str(i) for i in range(1, 5))}


def witnesses():
    yield ASCII, "(s:&[u8])->usize", "s.iter().position(|&b|b>=128).unwrap_or(s.len())", 1
    yield ASCII, "(s:&[u8])->usize", "for i in 0..s.len(){if s[i]>=128{return i}} s.len()", 1
    yield HAM, "(a:&[u8], b:&[u8])->usize", "a.iter().zip(b).map(|(x,y)|(x!=y) as usize).sum()", 1
    yield HAM, "(a:&[u8], b:&[u8])->usize", "a.iter().zip(b).filter(|(x,y)|x!=y).count()", 1
    yield SCAN + "1", "(s:&mut[u8])", (
        "s.iter_mut().reduce(|p,c| {*c=c.wrapping_add(*p); c});"), 1
    for d in range(1, 5):
        # A byte recurrence processes the tail too. chunks_exact_mut leaves
        # it alone, so lower the length to a whole number of chunks.
        yield SCAN + str(d), "(s:&mut[u8])", (
            f"for i in {d}..s.len(){{s[i]=s[i].wrapping_add(s[i-{d}])}}"), 1
        if d > 1:
            add = ",".join(f"v[{i}].wrapping_add(z[{i}])" for i in range(d))
            yield SCAN + str(d), "(s:&mut[u8])", (
                f"let mut z=[0u8;{d}];for v in s.chunks_exact_mut({d}){{let t=[{add}];"
                f"*<&mut [u8;{d}]>::try_from(v).unwrap()=t;z=t;}}"), d


def blocks(ir, match):
    end = ir.index("\n}", match.end())
    body = ir[match.end():end]
    body = re.sub(r";[^\n]*|, ![\w.]+ !\d+| #[0-9]+(?=[,\n]|$)", "", body)
    body = re.sub(r"^  (?:tail )?call void @llvm.experimental.noalias.scope.decl\(metadata !\d+\)$",
                  "", body, flags=re.M)
    # Some CGUs retain the Rust slice bound on umin. The call itself remains in the preheader.
    body = body.replace("@llvm.umin.i64(i64 range(i64 0, -9223372036854775808) ", "@llvm.umin.i64(i64 ")
    parts = LABEL.split(body)
    return {key: text.strip() for key, text in zip(parts[1::2], parts[2::2])}


def region(graph, entry):
    """Return an alpha-normal form, the inverse assignment and covered blocks."""
    match = TEST.fullmatch(graph[entry].splitlines()[-1].strip())
    if not match:
        return
    # rustc can put the loop on either side of the condition. The entire
    # branch including its original successor order stays in the comparison.
    a, b = match.groups()
    return normalize(graph, entry, a, b) or normalize(graph, entry, b, a)


def normalize(graph, entry, end, head):
    if end == entry or end == head or end not in graph:
        return
    order = {}
    todo = [entry]
    while todo:
        bb = todo.pop()
        if bb == end or bb in order:
            continue
        if bb not in graph or len(order) >= 32:
            return
        text = graph[bb]
        term = text.splitlines()[-1].strip()
        if not term.startswith("br "):
            return
        order[bb] = text
        todo.extend(EDGE.findall(term))
    phis = [line for line in graph[end].splitlines() if " = phi " in line]
    order[end] = "\n".join(phis)
    # PHIs at the top of a block are simultaneous. First number operands
    # in all ordinary instructions, then order PHIs by their first use.
    ids = {}
    for text in order.values():
        for line in text.splitlines():
            if " = phi " not in line:
                for value in re.findall(VALUE, line):
                    ids.setdefault(value, len(ids))
    # Include chains of PHI-only uses (notably remainder loop seeds).
    definitions = {line.split()[0]: line for text in order.values()
                   for line in text.splitlines() if " = phi " in line}
    work = list(ids)
    for value in work:
        for operand in re.findall(VALUE, definitions.get(value, "")):
            if operand not in ids:
                ids[operand] = len(ids)
                work.append(operand)
    for bb, text in order.items():
        lines = text.splitlines()
        lines.sort(key=lambda line: ids.get(line.split(" = ")[0].strip(), len(ids))
                   if " = phi " in line else len(ids) + 1)
        order[bb] = "\n".join(lines)
    text = "\n".join(f"%{bb}:\n{lines}" for bb, lines in order.items())
    norm = re.sub(VALUE, lambda m: "%" + str(ids.setdefault(m[0], len(ids))), text)
    return "\n".join(" ".join(line.split()) for line in norm.splitlines() if line.strip()), list(ids), order, end, head


def catalog(rustc, flags):
    recipes = list(witnesses())
    source = "\n".join(f"#[inline(never)] #[no_mangle] pub fn w{i}{sig}{{{body}}}"
                       for i, (_, sig, body, _) in enumerate(recipes))
    ir = subprocess.check_output([rustc, "--edition=2021", "--crate-name=pare_regions",
                                  "--crate-type=lib", "-O", *flags, "--emit=llvm-ir", "-o", "-", "-"],
                                 input=source.encode(), close_fds=False).decode()
    table = {}
    for m in DEF.finditer(ir):
        if not re.fullmatch(r"w\d+", m[2]):
            continue
        key, _, _, stride = recipes[int(m[2][1:])]
        graph = blocks(ir, m)
        entry = next(iter(graph))
        r = region(graph, entry)
        if not r:
            continue
        norm, ids, _, end, _ = r
        args = re.findall(VALUE, m[3])
        if key == HAM:
            length = re.search(rf"({VALUE}) = .*@llvm\.umin\.i64\(", graph[entry])
            if not length:
                continue
            args = [args[0], args[2], length[1]]
        result = re.search(rf"ret i64 ({VALUE})", graph[end])
        if key in (ASCII, HAM) and not result:
            continue
        binding = key, stride, [ids.index(a) for a in args], ids.index(result[1]) if result else None
        if norm in table and table[norm] != binding:
            raise ValueError("ambiguous loop witness")
        table[norm] = binding
    return table


def discover(path, scanner, get_catalog):
    report = json.loads(subprocess.check_output([scanner, path, "--json"]))
    candidates = defaultdict(dict)
    for hit in report["findings"]:
        if hit["recommended_cert"] in KEYS:
            candidates[hit["symbol"]][hit["block"]] = hit["recommended_cert"]
    if not candidates:
        return []
    table = get_catalog()
    sites = []
    for m in DEF.finditer(Path(path).read_text()):
        hits = candidates.get(m[2])
        if not hits:
            continue
        graph = blocks(m.string, m)
        covered = set()
        for entry in graph:
            r = region(graph, entry)
            if not r or r[0] not in table:
                continue
            norm, ids, order, end, head = r
            key, stride, indices, result = table[norm]
            if not any(hits.get(b) == key for b in order if b != end):
                continue
            if covered.intersection(order):
                raise ValueError("overlapping Pare loop regions")
            covered.update(set(order) - {end})
            site = dict(function=m[2], cert=key, args=[ids[i] for i in indices],
                        preheader=entry, header=head, exit=end, threshold=128, chunks=stride)
            if result is not None:
                site["result"] = ids[result]
            sites.append(site)
    return sites


def plan(path, sites):
    return dict(schema="pare.llvm.v1", input_sha256=digest(path.read_bytes()), sites=sites)

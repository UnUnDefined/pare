//! Modules of a web application, in JavaScript, TypeScript and TSX.
use crate::text::WORDS;
use crate::{Rng, Sum, drive};
use oxc_allocator::Allocator;
use oxc_ast::AstKind;
use oxc_ast_visit::Visit;
use oxc_parser::{Parser, ParserReturn};
use oxc_span::{GetSpan, SourceType};

pub struct Site {
    files: Vec<(String, SourceType)>,
    arena: Allocator,
}

fn upper(s: &str) -> String {
    s[..1].to_uppercase() + &s[1..]
}

fn service(r: &mut Rng, a: &str, b: &str, c: &str) -> String {
    let (n, m) = (1 + r.below(900), 1 + r.below(30));
    format!(
        "  /**\n   * Loads one {a} with its {b}, at most {n} at a time.\n   * @param id what the server calls it\n   */\n  async load{A}(id: string, options: {{ limit?: number; {b}?: boolean }} = {{}}): Promise<{A}Record | null> {{\n    const {{ limit = {n}, {b} = false }} = options;\n    if (this.#{c}.has(id) && !{b}) return this.#{c}.get(id) ?? null;\n    try {{\n      const answer = await fetch(`${{this.base}}/api/v{m}/{a}s/${{encodeURIComponent(id)}}?limit=${{limit}}`, {{ headers: {{ 'x-{b}': String({b}) }}, signal: AbortSignal.timeout({n}_000) }});\n      if (!answer.ok || answer.status >= 400) throw new Error(`{a} ${{id}}: ${{answer.status}}`);\n      const record = (await answer.json()) as {A}Record;\n      this.#{c}.set(id, {{ ...record, seen: Date.now() - 0x{n:x} }});\n      return record;\n    }} catch (error) {{\n      this.retries += 1; // the next call starts over\n      if (this.retries > {m}) throw error;\n      return null;\n    }} finally {{\n      this.pending.delete(id);\n    }}\n  }}\n\n",
        A = upper(a)
    )
}

fn helper(r: &mut Rng, a: &str, b: &str, c: &str, k: usize) -> String {
    let (n, m) = (1 + r.below(900), 2 + r.below(30));
    match r.below(4) {
        0 => format!("export const {a}By{B}{k} = (list, key = '{c}') =>\n  list.filter((x) => x.{b} !== undefined && x[key] >= {n}).map(({{ {b}, ...rest }}, i) => ({{ id: `${{key}}-${{i}}`, {b}: {b} * {m} + 0.{n}, ...rest }})).sort((p, q) => p.{b} - q.{b} || (p.id < q.id ? -1 : 1));\n\n", B = upper(b)),
        1 => format!("export function parse{A}{k}(text) {{\n  const out = {{ {b}: [], {c}: null, total: 0 }};\n  for (const line of text.split(/\\r?\\n/)) {{\n    const hit = /^\\s*([\\w-]+)\\s*[:=]\\s*\"?([^\"#]*)\"?/.exec(line);\n    if (!hit) continue;\n    switch (hit[1]) {{\n      case '{a}':\n      case '{b}':\n        out.{b}.push(hit[2].trim());\n        break;\n      case '{c}':\n        out.{c} = Number.parseInt(hit[2], {m}) || {n};\n        break;\n      default:\n        out.total++;\n    }}\n  }}\n  return out;\n}}\n\n", A = upper(a)),
        2 => format!("export function* {a}Pages{k}(all, size = {m}) {{\n  let at = 0;\n  while (at < all.length) {{\n    const page = all.slice(at, (at += size));\n    if (page.some((x) => x?.{b}?.{c} === {n})) yield {{ page, last: at >= all.length }};\n    else yield* page.flatMap((x) => (typeof x === 'object' ? Object.entries(x) : [[x, !0]]));\n  }}\n}}\n\n"),
        _ => format!("// Mixes the bits of a {a}, for buckets of {b}\nexport function {a}Mix{k}(x) {{\n  let h = (x ^ 0x{n:x}) >>> 0;\n  for (let i = 0; i < {m}; i += 1) {{\n    h = Math.imul(h ^ (h >>> 15), h | {n});\n    h ^= h + Math.imul(h ^ (h >>> 7), 61 | h);\n  }}\n  return ((h ^ (h >>> 14)) >>> 0) / 4294967296;\n}}\n\n"),
    }
}

fn view(r: &mut Rng, a: &str, b: &str, c: &str) -> String {
    let (n, m) = (1 + r.below(900), 2 + r.below(30));
    format!(
        "type {A}Props = {{ items: readonly {A}[]; {b}?: string | null; onPick: (id: {A}['id'], index: number) => void }};\n\nexport function {A}List{n}({{ items, {b} = null, onPick }}: {A}Props) {{\n  const [open, setOpen] = useState<Record<string, boolean>>({{}});\n  const shown = useMemo(() => items.filter((x) => !{b} || x.{b}.toLowerCase().includes({b})), [items, {b}]);\n  useEffect(() => {{\n    const timer = setInterval(() => setOpen((old) => ({{ ...old, {c}: !old.{c} }})), {n});\n    return () => clearInterval(timer);\n  }}, []);\n  if (shown.length === 0) return <p className=\"empty\">Nothing for {{{b} ?? 'all'}} yet</p>;\n  return (\n    <section className={{open.{c} ? 'list open' : 'list'}} aria-label=\"{a}s\">\n      {{shown.slice(0, {m}).map((x, i) => (\n        <button key={{x.id}} type=\"button\" onClick={{() => onPick(x.id, i)}} disabled={{x.{c} > {n}}}>\n          <strong>{{x.{b}}}</strong> &middot; <span title={{`${{x.{c}}} of {n}`}}>{{x.{c}.toFixed(1)}}</span>\n        </button>\n      ))}}\n    </section>\n  );\n}}\n\n",
        A = upper(a)
    )
}

fn site() -> Site {
    let mut r = Rng::new(0x0a11_ce15);
    let plain: Vec<&str> = WORDS[..32].iter().copied().filter(|w| *w != "export").collect();
    let files = (0..36)
        .map(|i| {
            let (a, b, c) = (*r.pick(&plain), *r.pick(&plain), *r.pick(&plain));
            let mut out = format!("import {{ {a} as first, type {} }} from '../{b}/{c}.js';\nimport * as {c}Tools from \"@app/{c}\";\n", upper(b)).replace("type ", if i % 3 == 0 { "" } else { "type " });
            let parts = 3 + r.skewed(12);
            match i % 3 {
                0 => (0..parts).for_each(|k| out += &helper(&mut r, plain[(i + 5 * k) % plain.len()], plain[(i + 7 * k + 1) % plain.len()], plain[(i + 11 * k + 2) % plain.len()], k)),
                1 => {
                    out += &format!("\nexport interface {A}Record {{\n  readonly id: string;\n  {b}: number | undefined;\n  tags: Array<'{a}' | '{c}'>;\n  seen?: number;\n}}\n\nexport class {A}Service<T extends {A}Record = {A}Record> extends {c}Tools.Base<T> implements Disposable {{\n  #{c} = new Map<string, T>();\n  protected retries = 0;\n  constructor(private readonly base: string, readonly pending = new Set<string>()) {{\n    super(base);\n  }}\n\n", A = upper(a));
                    (0..parts).for_each(|_| {
                        let (x, y) = (*r.pick(&plain), *r.pick(&plain));
                        out += &service(&mut r, x, y, c);
                    });
                    out += "  [Symbol.dispose](): void {\n    this.pending.clear();\n  }\n}\n";
                }
                _ => {
                    out += "import { useEffect, useMemo, useState } from 'react';\n\n";
                    (0..parts).for_each(|k| out += &view(&mut r, plain[(i + 3 * k) % plain.len()], plain[(i + 5 * k + 1) % plain.len()], plain[(i + 7 * k + 2) % plain.len()]));
                }
            }
            (out, [SourceType::mjs(), SourceType::ts(), SourceType::tsx()][i % 3])
        })
        .collect();
    Site { files, arena: Allocator::default() }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn work_oxc_modules(s: &mut Site) -> Vec<ParserReturn<'static>> {
    // SAFETY: `drive` drops the trees before `prepare` empties the arena, and the state after both.
    let s: &'static Site = unsafe { &*(s as *const Site) };
    s.files.iter().map(|(text, kind)| Parser::new(&s.arena, text, *kind).parse()).collect()
}

struct Nodes(Sum);

impl<'a> Visit<'a> for Nodes {
    fn enter_node(&mut self, kind: AstKind<'a>) {
        let at = kind.span();
        self.0.add((kind.ty() as u64) << 56 | (at.start as u64) << 28 | at.end as u64);
    }
}

pub fn oxc_modules(name: &str) {
    drive(name, site(), |s| s.arena.reset(), work_oxc_modules, |_, trees| {
        let mut nodes = Nodes(Sum::new());
        for t in trees {
            assert!(!t.fatal_error && t.diagnostics.is_empty(), "{:?}", t.diagnostics);
            nodes.visit_program(&t.program);
            nodes.0.add(t.program.comments.len() as u64);
        }
        nodes.0.end()
    });
}

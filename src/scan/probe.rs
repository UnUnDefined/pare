//! Runs one region on made-up inputs and writes down what was seen. Every line of the result is either a
//! refutation (a guard that was seen both ways, a law that failed on a legal input) or a guess that
//! `hacks.gate` has to prove. Nothing here certifies anything.
use super::contract::{Op, Region};
use super::eval::{Check, Marks, Plane, Program, LANES};
use super::gf2;
use super::inputs::{Inputs, Rng, Rows};
use super::isa::{self, Library};
use super::json::{self, Tape};
use super::laws;
use super::wide::U256;
use std::collections::HashMap;
use std::fmt::Write;
use std::time::Instant;

/// Beyond these sizes the provers do not try either (acyclic_hacks.py, isa_cover.py, algebra.py).
const GUARD_NODES: usize = 4000;
const COVER_NODES: usize = 4000;
const LAW_NODES: usize = 6000;

const BLOCKS: usize = 16; // of random inputs to find 64 good ones, and four times as many to find any that go round again
const ENOUGH: usize = 8; // good inputs before a guard that never moved means anything, as in DeadGuardElim
const AIMS: usize = 6; // ways to push one guard
const EFFORT: usize = 1 << 21; // operations on 64 lanes spent on pushing guards, per region
const TESTS: usize = 64; // conditions that tell one path from another
const PATHS: usize = 16; // listed

#[derive(Default)]
pub struct Scratch {
    planes: Vec<Plane>,
    library: Library,
}

/// Numbers for the summary.
#[derive(Default, Clone, Copy)]
pub struct Tally {
    pub guards: usize,
    /// Still constant after the first 64 inputs, and at the end.
    pub early: usize,
    pub left: usize,
    pub pieces: usize,
    pub covers: usize,
    pub laws: usize,
    pub states: usize,
    pub lawful: usize,
    pub untested: usize,
    /// Running random inputs, pushing guards, testing laws, looking for instructions.
    pub seconds: [f64; 4],
}

#[derive(Clone, Copy, PartialEq)]
enum What {
    Exit,
    Effect,
    Node,
}

struct Guard {
    what: What,
    /// Which exit, effect or node.
    index: u32,
    node: u32,
    seen: [bool; 2],
}

impl Guard {
    /// Seen one way only, and that way is worth a proof. An exit that is always taken is not.
    fn suspect(&self) -> bool {
        match self.what {
            What::Node => self.seen[0] != self.seen[1],
            _ => self.seen == [true, false],
        }
    }
}

/// The conditions DeadGuardElim asks about: exits, accesses, choices, and the tests they are made of.
fn guards(r: &Region) -> Vec<Guard> {
    let inner = |n: u32| r.nodes[n as usize].op.arity() > 0;
    let mut named = vec![false; r.nodes.len()];
    let mut out = vec![];
    let conditions = r
        .exits
        .iter()
        .map(|x| x.cond)
        .enumerate()
        .map(|(i, n)| (What::Exit, i, n));
    for (what, i, node) in conditions.chain(
        r.effects
            .iter()
            .map(|e| e.guard)
            .enumerate()
            .map(|(i, n)| (What::Effect, i, n)),
    ) {
        named[node as usize] = true;
        if inner(node) {
            out.push(Guard {
                what,
                index: i as u32,
                node,
                seen: [false; 2],
            });
        }
    }
    let mut tests = vec![false; r.nodes.len()];
    let (mut stack, mut met) = (
        (0..r.nodes.len() as u32)
            .filter(|&n| named[n as usize])
            .collect::<Vec<_>>(),
        Marks::default(),
    );
    met.reset(r.nodes.len());
    while let Some(i) = stack.pop() {
        let n = &r.nodes[i as usize];
        if met.first(i) && n.w == 1 {
            match n.op {
                Op::And | Op::Or | Op::Not | Op::Xor => stack.extend(n.args()),
                _ => tests[i as usize] = true,
            }
        }
    }
    r.nodes
        .iter()
        .filter(|n| n.op == Op::Ite)
        .for_each(|n| tests[n.args()[0] as usize] = true);
    for i in (0..r.nodes.len() as u32).filter(|&i| tests[i as usize] && !named[i as usize]) {
        if inner(i) && r.nodes[i as usize].op != Op::Not {
            out.push(Guard {
                what: What::Node,
                index: i,
                node: i,
                seen: [false; 2],
            });
        }
    }
    out
}

/// What was seen on all inputs that count.
struct Watch {
    guards: Vec<Guard>,
    tests: Vec<u32>,
    more_tests: bool,
    paths: HashMap<u64, usize>,
    exits: Vec<usize>,
    stays: usize,
    runs: usize,
}

impl Watch {
    fn new(r: &Region) -> Watch {
        let live = r.live();
        let mut tests: Vec<u32> = r.exits.iter().map(|x| x.cond).collect();
        tests.extend(
            (0..r.nodes.len())
                .filter(|&i| live[i] && r.nodes[i].op == Op::Ite)
                .map(|i| r.nodes[i].args()[0]),
        );
        let mut met = Marks::default();
        met.reset(r.nodes.len());
        tests.retain(|&t| r.nodes[t as usize].op.arity() > 0 && met.first(t));
        let more_tests = tests.len() > TESTS;
        tests.truncate(TESTS);
        Watch {
            guards: guards(r),
            tests,
            more_tests,
            paths: HashMap::new(),
            exits: vec![0; r.exits.len()],
            stays: 0,
            runs: 0,
        }
    }

    /// The lanes in `lanes` count.
    fn see(&mut self, r: &Region, p: &Program, planes: &[Plane], lanes: u64) {
        if lanes == 0 {
            return;
        }
        self.runs += lanes.count_ones() as usize;
        for g in &mut self.guards {
            let b = p.bits(planes, g.node);
            g.seen[1] |= b & lanes != 0;
            g.seen[0] |= !b & lanes != 0;
        }
        for (x, n) in r.exits.iter().zip(&mut self.exits) {
            *n += (p.bits(planes, x.cond) & lanes).count_ones() as usize;
        }
        self.stays += r
            .backedge
            .map_or(0, |b| (p.bits(planes, b) & lanes).count_ones() as usize);
        let mut path = [0u64; LANES];
        for (k, &t) in self.tests.iter().enumerate() {
            let b = p.bits(planes, t);
            path.iter_mut()
                .enumerate()
                .for_each(|(lane, path)| *path |= (b >> lane & 1) << k);
        }
        (0..LANES)
            .filter(|lane| lanes >> lane & 1 == 1)
            .for_each(|lane| *self.paths.entry(path[lane]).or_default() += 1);
    }

    fn suspects(&self) -> usize {
        self.guards.iter().filter(|g| g.suspect()).count()
    }
}

struct Run<'a, 'p, 'r> {
    region: &'r Region,
    program: &'p Program<'r>,
    inputs: Inputs<'p, 'r>,
    planes: &'a mut Vec<Plane>,
    watch: Watch,
    rows: Rows,
    /// Rows after which the loop goes round again.
    again: Rows,
    rng: Rng,
}

impl Run<'_, '_, '_> {
    fn see(&mut self, lanes: u64) {
        self.watch
            .see(self.region, self.program, self.planes, lanes);
        self.inputs.keep(&mut self.rows, self.planes, lanes);
        if let Some(b) = self.region.backedge {
            let lanes = lanes & self.program.bits(self.planes, b);
            self.inputs.keep(&mut self.again, self.planes, lanes);
        }
    }

    /// Up to 64 inputs that meet every condition. Returns the number of suspects after the first ones.
    fn explore(&mut self) -> usize {
        let mut early = None;
        for round in 0..4 * BLOCKS {
            let lanes = self.inputs.block(self.planes, round, &mut self.rng);
            self.see(lanes);
            if early.is_none() && self.watch.runs >= ENOUGH {
                early = Some(self.watch.suspects());
            }
            if round >= BLOCKS && (self.region.backedge.is_none() || self.again.count >= ENOUGH) {
                break;
            }
            if self.rows.count == LANES
                && round > 0
                && (self.region.backedge.is_none() || self.again.count >= LANES / 2)
            {
                break;
            }
        }
        early.unwrap_or(self.watch.suspects())
    }

    /// Every value of each byte that a suspect depends on.
    fn sweep(&mut self) {
        let mut below = vec![false; self.program.atoms.len()];
        for g in self.watch.guards.iter().filter(|g| g.suspect()) {
            self.program
                .support(g.node, &mut self.inputs.seen)
                .into_iter()
                .for_each(|a| below[a as usize] = true);
        }
        let narrow = |a: &usize| below[*a] && (2..=8).contains(&self.program.atoms[*a].w);
        let atoms: Vec<usize> = (0..below.len()).filter(narrow).take(16).collect();
        for a in atoms {
            let size = 1usize << self.program.atoms[a].w;
            for first in (0..size).step_by(LANES) {
                let count = self.rows.count;
                let turn = self.rng.below(count as u64) as usize;
                self.inputs
                    .load(&self.rows, self.planes, |lane| (lane + turn) % count);
                self.inputs.sweep(a, self.planes, first as u64);
                self.program.run(self.planes);
                let lanes = Check::every(&self.inputs.checks, self.planes);
                self.see(lanes);
            }
        }
    }

    /// Solves for the inputs that would clear a suspect.
    fn push(&mut self) {
        let mut effort = 0;
        for choose in 0..AIMS {
            for k in 0..self.watch.guards.len() {
                let g = &self.watch.guards[k];
                if !g.suspect() || effort > EFFORT {
                    continue;
                }
                let (node, wanted) = (g.node, !g.seen[1]);
                effort += 2 * self.program.len() + 64;
                if let Some(lanes) =
                    self.inputs
                        .aim(&self.rows, self.planes, node, wanted, choose, &mut self.rng)
                {
                    self.see(lanes);
                }
            }
        }
        if let Some(b) = self.region.backedge.filter(|_| self.again.count < 16) {
            for choose in 0..AIMS {
                if let Some(lanes) =
                    self.inputs
                        .aim(&self.rows, self.planes, b, true, choose, &mut self.rng)
                {
                    self.see(lanes);
                }
            }
        }
    }
}

fn list<T: std::fmt::Display>(items: impl IntoIterator<Item = T>) -> String {
    let mut out = String::from("[");
    for (i, x) in items.into_iter().enumerate() {
        let _ = write!(out, "{}{x}", if i > 0 { "," } else { "" });
    }
    out + "]"
}

/// Values of at most a byte that come from one input of at most a byte: all of them, and which byte lookups
/// can compute them.
fn byte_maps(r: &Region, p: &Program, planes: &mut [Plane], checks: &mut Marks) -> Vec<String> {
    let mut roots: Vec<u32> = r
        .exits
        .iter()
        .flat_map(|x| x.values.iter().chain(&x.live_outs).chain([&x.cond]))
        .copied()
        .collect();
    roots.extend(r.effects.iter().flat_map(|e| e.uses.iter().copied()));
    roots.extend(r.phis.iter().filter(|p| p.affine.is_none()).map(|p| p.next));
    roots.sort_unstable();
    roots.dedup();
    let mut out = vec![];
    for root in roots.into_iter().rev() {
        let w = r.nodes[root as usize].w;
        if w > 64 || p.step_of(root).is_none() || out.len() >= 8 {
            continue;
        }
        let [atom] = p.support(root, checks)[..] else {
            continue;
        };
        let a = p.atoms[atom as usize];
        if !(2..=8).contains(&a.w) {
            continue;
        }
        let steps = p.cone(&[root], &[], checks);
        let mut table = vec![];
        for first in (0..1u64 << a.w).step_by(LANES) {
            planes[a.slot as usize] = Plane(std::array::from_fn(|lane| {
                (first + lane as u64) & ((1 << a.w) - 1)
            }));
            p.run_some(planes, &steps);
            table.extend((0..LANES.min(1 << a.w)).map(|lane| p.value(planes, root, lane).low128()));
        }
        // Copies, and values that never change, are no lookups.
        if table.iter().enumerate().all(|(x, &v)| v == x as u128)
            || table.iter().all(|&v| v == table[0])
        {
            continue;
        }
        let mut fits = vec![];
        if a.w == 8 {
            if gf2::class_pair(&table).is_some() && w == 1 {
                fits.push("\"pshufb_pair\"");
            }
            if w <= 8 {
                if gf2::map_pair(&table).is_some() {
                    fits.push("\"pshufb_and\"");
                }
                let cols: Vec<u128> = (0..8).map(|j| table[1 << j] ^ table[0]).collect();
                if table
                    .iter()
                    .enumerate()
                    .all(|(x, &v)| gf2::apply(&cols, x as u128) ^ table[0] == v)
                {
                    fits.push("\"gf2p8affineqb\"");
                }
            }
        }
        let folds =
            a.w == 8 && (0..256).all(|x| table[x] == if x < 128 { table[x & 15] } else { 0 });
        if w <= 8 && (a.w <= 4 || folds) {
            fits.push("\"pshufb\"");
        }
        let digits = (w as usize).div_ceil(4);
        let text: String = if w == 1 {
            table
                .chunks(4)
                .rev()
                .map(|c| format!("{:x}", c.iter().rev().fold(0, |r, b| r << 1 | b)))
                .collect()
        } else {
            table.iter().map(|v| format!("{v:0digits$x}")).collect()
        };
        out.push(format!("{{\"node\":{root},\"from\":\"{} {}\",\"bits\":[{},{w}],\"table\":\"{text}\",\"fits\":{}}}", a.kind.name(), a.x, a.w, list(fits)));
    }
    out
}

/// The part of a result that depends on the contract alone.
pub fn probe(region: &Region, seed: u64, scratch: &mut Scratch) -> Result<(String, Tally), String> {
    let mut clock = Instant::now();
    let mut lap = || {
        std::mem::replace(&mut clock, Instant::now())
            .elapsed()
            .as_secs_f64()
    };
    let program = Program::new(region)?;
    program.prepare(&mut scratch.planes);
    let inputs = Inputs::new(region, &program);
    let (rows, again) = (inputs.rows(), inputs.rows());
    let mut run = Run {
        region,
        program: &program,
        inputs,
        planes: &mut scratch.planes,
        watch: Watch::new(region),
        rows,
        again,
        rng: Rng(seed),
    };
    let mut tally = Tally {
        guards: run.watch.guards.len(),
        ..Tally::default()
    };
    tally.early = run.explore();
    tally.seconds[0] = lap();
    let small = region.nodes.len() <= GUARD_NODES;
    if run.rows.count > 0 && small && run.watch.suspects() > 0 {
        run.sweep();
        run.push();
    }
    let tested = run.watch.runs >= ENOUGH;
    tally.untested = !tested as usize;
    tally.left = if tested {
        run.watch.suspects()
    } else {
        run.watch.guards.len()
    };

    tally.seconds[1] = lap();
    let laws = if region.is_loop && region.nodes.len() <= LAW_NODES && region.floats.is_empty() {
        laws::find(region, &run.inputs, run.planes, &run.again, &mut run.rng)
    } else {
        laws::Laws {
            found: vec![],
            rows: 0,
        }
    };
    tally.seconds[2] = lap();
    let Run { watch, again, .. } = run;
    let maps = if small {
        byte_maps(region, &program, &mut scratch.planes, &mut Marks::default())
    } else {
        vec![]
    };
    let (covers, tried, matched) = if region.nodes.len() <= COVER_NODES {
        isa::covers(region, &program, &mut scratch.planes, &mut scratch.library)
    } else {
        (vec![], 0, 0)
    };
    tally.seconds[3] = lap();
    (tally.pieces, tally.covers) = (tried, matched);
    for law in laws
        .found
        .iter()
        .filter(|l| l.states.len() == 1 && region.phis[l.states[0] as usize].affine.is_none())
    {
        tally.states += 1;
        tally.lawful += law.can.as_ref().is_none_or(|can| !can.is_empty()) as usize;
    }
    tally.laws = laws.found.iter().flat_map(|l| &l.can).map(Vec::len).sum();

    let mut out = String::new();
    let _ = write!(
        out,
        "\"nodes\":{},\"runs\":{},\"tested\":{tested},\"guards\":{{",
        region.nodes.len(),
        watch.runs
    );
    for (k, (what, name)) in [
        (What::Exit, "exit"),
        (What::Effect, "effect"),
        (What::Node, "node"),
    ]
    .into_iter()
    .enumerate()
    {
        let all = || watch.guards.iter().filter(|g| g.what == what);
        let never =
            |value: usize| list(all().filter(|g| tested && !g.seen[value]).map(|g| g.index));
        let comma = if k > 0 { "," } else { "" };
        let _ = write!(
            out,
            "{comma}\"{name}\":{{\"tried\":{},\"never_true\":{},\"never_false\":{}}}",
            all().count(),
            never(1),
            never(0)
        );
    }
    let panics = region
        .exits
        .iter()
        .enumerate()
        .filter(|(_, x)| x.leaves == super::contract::Leaves::Panic)
        .map(|(i, _)| i);
    let _ = write!(out, "}},\"panics\":{}", list(panics));
    let laws_text = laws.found.iter().map(|l| {
        format!(
            "{{\"states\":{},\"w\":{},\"can\":{}}}",
            list(&l.states),
            l.width,
            l.can.as_ref().map_or("null".into(), list)
        )
    });
    let _ = write!(
        out,
        ",\"laws\":{},\"law_runs\":{}",
        list(laws_text),
        if laws.rows > 0 { again.count } else { 0 }
    );
    let covers = covers.iter().map(|c| {
        format!(
            "{{\"root\":{},\"leaves\":{},\"op\":\"{}\",\"params\":{{{}}},\"work\":{}}}",
            c.root,
            list(&c.leaves),
            c.op,
            c.params,
            c.work
        )
    });
    let _ = write!(
        out,
        ",\"pieces\":{tried},\"covers\":{},\"byte_maps\":{}",
        list(covers),
        list(maps)
    );
    let mut paths: Vec<(u64, usize)> = watch.paths.into_iter().collect();
    paths.sort_unstable_by_key(|&(p, n)| (std::cmp::Reverse(n), p));
    let shown = paths
        .iter()
        .take(PATHS)
        .map(|(p, n)| format!("[\"{p:x}\",{n}]"));
    let _ = write!(
        out,
        ",\"paths\":{{\"tests\":{},\"more_tests\":{},\"distinct\":{},\"seen\":{},\"exits\":{},\"stays\":{}}}",
        list(&watch.tests),
        watch.more_tests,
        paths.len(),
        list(shown),
        list(&watch.exits),
        watch.stays
    );
    Ok((out, tally))
}

pub struct TraceRows {
    atoms: Vec<(Op, u32, u16)>,
    values: Vec<Vec<U256>>,
}

impl TraceRows {
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut tape = Tape::default();
        let v = json::parse(text.as_bytes(), &mut tape).map_err(|e| e.to_string())?;
        let mut atoms = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for name in v.get("atoms").ok_or("missing atoms")?.array()? {
            let mut fields = name.array()?;
            let kind = fields
                .next()
                .and_then(|v| v.text())
                .and_then(|s| Op::named(s.as_bytes()))
                .filter(|op| op.arity() == 0 && *op != Op::Const)
                .ok_or("invalid atom kind")?;
            let x = fields
                .next()
                .and_then(|v| v.index())
                .ok_or("invalid atom index")?;
            let width = fields
                .next()
                .and_then(|v| v.index())
                .filter(|w| (1..=256).contains(w))
                .ok_or("invalid atom width")? as u16;
            let key = (kind, x, width);
            if fields.next().is_some() || !seen.insert(key) {
                return Err("invalid or duplicate atom".into());
            }
            atoms.push(key);
        }
        let mut values = Vec::new();
        for row in v.get("rows").ok_or("missing rows")?.array()? {
            if values.len() == LANES {
                return Err(format!("expected at most {LANES} rows"));
            }
            let row = row
                .array()?
                .map(|v| v.wide().ok_or("invalid row value"))
                .collect::<Result<Vec<_>, _>>()?;
            if row.len() != atoms.len() {
                return Err("expected one value per atom".into());
            }
            values.push(row);
        }
        Ok(Self { atoms, values })
    }
}

/// For tests: inputs, which conditions they meet, and the value of every node, in hexadecimal. `given` are
/// rows as [[kind, x, width], ...] and [[value, ...], ...] that take the place of made-up ones.
pub fn trace(
    region: &Region,
    digest: &str,
    seed: u64,
    given: Option<&TraceRows>,
    scratch: &mut Scratch,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let program = Program::new(region)?;
    let planes = &mut scratch.planes;
    program.prepare(planes);
    let (inputs, mut rng, mut count) = (Inputs::new(region, &program), Rng(seed), LANES);
    if let Some(rows) = given {
        let slots: HashMap<_, _> = program
            .atoms
            .iter()
            .map(|a| ((a.kind, a.x, a.w), a.slot))
            .collect();
        count = rows.values.len();
        for (k, &key) in rows.atoms.iter().enumerate() {
            let &slot = slots.get(&key).ok_or("atom does not match contract")?;
            let w = key.2;
            for (lane, row) in rows.values.iter().enumerate() {
                super::eval::put(planes, slot, w, lane, row[k].and(U256::mask(w as u32)));
            }
        }
        program.run(planes);
    } else {
        // The second round has the values that are made for this region.
        for round in 0..=(rng.below(2) as usize) {
            inputs.block(planes, round, &mut rng);
        }
    }
    let lanes = |some: &dyn Fn(&Check) -> bool| {
        inputs
            .checks
            .iter()
            .filter(|c| some(c))
            .fold(!0, |r, c| r & c.lanes(planes))
    };
    let (ok, turns) = (
        lanes(&|c| !matches!(c, Check::AtMost { .. })),
        lanes(&|c| matches!(c, Check::AtMost { .. })),
    );
    let atoms = program
        .atoms
        .iter()
        .map(|a| format!("[\"{}\",{},{}]", a.kind.name(), a.x, a.w));
    let mut text = format!("{{\"digest\":\"{digest}\",\"count\":{count},\"ok\":\"{ok:x}\",\"turns\":\"{turns:x}\",\"atoms\":{},\"rows\":[", list(atoms));
    for lane in 0..count {
        let row = program
            .atoms
            .iter()
            .map(|a| format!("\"{:x}\"", super::eval::get(planes, a.slot, a.w, lane)));
        let _ = write!(text, "{}{}", if lane > 0 { "," } else { "" }, list(row));
    }
    text += "],\"values\":[";
    for lane in 0..count {
        let row = (0..region.nodes.len() as u32)
            .map(|n| format!("\"{:x}\"", program.value(planes, n, lane)));
        let _ = write!(text, "{}{}", if lane > 0 { "," } else { "" }, list(row));
    }
    out.extend_from_slice(text.as_bytes());
    out.extend_from_slice(b"]}\n");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::contract::tests::{function, region};
    use super::*;

    fn scan(nodes: &str, args: &str, conditions: &str) -> String {
        let text = function(nodes, args).replace(
            r#""entry_conditions":[]"#,
            &format!(r#""entry_conditions":{conditions}"#),
        );
        probe(&region(&text).unwrap(), 1, &mut Scratch::default())
            .unwrap()
            .0
    }

    #[test]
    fn dead_and_live_choices() {
        // ite on x > 5 (both ways), on (x & 7) > 7 (never), and on x == 0x12345678 (rare, but possible).
        let nodes = r#"{"op":"arg","w":64,"x":0},{"op":"const","w":64,"v":"5"},{"op":"ugt","w":1,"a":[1,2]},{"op":"ite","w":64,"a":[3,1,2]},
            {"op":"const","w":64,"v":"7"},{"op":"and","w":64,"a":[1,5]},{"op":"ugt","w":1,"a":[6,5]},{"op":"ite","w":64,"a":[7,1,2]},
            {"op":"const","w":64,"v":"305419896"},{"op":"eq","w":1,"a":[1,9]},{"op":"ite","w":64,"a":[10,1,2]}"#;
        let out = scan(nodes, "{}", "[]");
        assert!(
            out.contains(r#""node":{"tried":3,"never_true":[7],"never_false":[]}"#),
            "{out}"
        );
        // Under the condition x > 5 the first choice is settled, too.
        let out = scan(nodes, "{}", "[3]");
        assert!(
            out.contains(r#""node":{"tried":3,"never_true":[7],"never_false":[3]}"#),
            "{out}"
        );
    }

    #[test]
    fn small_byte_map_and_unreachable_region() {
        let nodes = r#"{"op":"arg","w":2,"x":0},{"op":"ctlz","w":2,"a":[1]}"#;
        assert!(scan(nodes, "{}", "[]").contains(r#""table":"2100""#));
        let never = scan(r#"{"op":"const","w":1,"v":0}"#, "", "[1]");
        assert!(never.contains(r#""runs":0,"tested":false"#));
        let empty = probe(&Region::default(), 1, &mut Scratch::default()).unwrap();
        assert!(empty.0.contains(r#""nodes":0"#));
    }

    #[test]
    fn rows_check_shape_and_select_atoms_by_width() {
        for bad in [
            r#"{"rows":[],"atoms":[[]]}"#,
            r#"{"rows":{},"atoms":[]}"#,
            r#"{"rows":[[]],"atoms":[["arg",0,8]]}"#,
            r#"{"rows":[[1]],"atoms":[["arg",0]]}"#,
            r#"{"rows":[["?"]],"atoms":[["arg",0,8]]}"#,
            r#"{"rows":[[1,2]],"atoms":[["arg",0,8],["arg",0,8]]}"#,
        ] {
            assert!(TraceRows::parse(bad).is_err(), "{bad}");
        }
        let r = region(&function(
            r#"{"op":"arg","w":8,"x":0},{"op":"arg","w":24,"x":0}"#,
            "",
        ))
        .unwrap();
        let rows =
            TraceRows::parse(r#"{"rows":[[255,17]],"atoms":[["arg",0,8],["arg",0,24]]}"#).unwrap();
        let mut out = vec![];
        trace(&r, "d", 1, Some(&rows), &mut Scratch::default(), &mut out).unwrap();
        assert!(String::from_utf8(out)
            .unwrap()
            .contains(r#""values":[["1","ff","11"]]"#));
    }

    #[test]
    fn one_piece_can_have_multiple_covers() {
        let r = region(&function(
            r#"{"op":"arg","w":4,"x":0},{"op":"const","w":4,"v":1},
            {"op":"and","w":4,"a":[1,2]},{"op":"and","w":4,"a":[3,2]},
            {"op":"and","w":4,"a":[4,2]},{"op":"and","w":4,"a":[5,2]}"#,
            "{}",
        ))
        .unwrap();
        let (output, tally) = probe(&r, 1, &mut Scratch::default()).unwrap();
        assert_eq!((tally.pieces, tally.covers), (1, 1));
        assert_eq!(output.matches(r#""root":6"#).count(), 2);
    }
}

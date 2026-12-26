//! The inner loop of `model_check.check_instructions`: one instruction on many random states, by its formulas and by this processor.
//!
//! It draws the same numbers in the same order as the Python there, runs the same stub, and compares the same bits. It only ever says "these trials agree". At the first
//! trial that does not, or that Python would refuse, it stops with the generator as it was before that trial, and Python does it again and says what it has to say.
use crate::eval::{Program, Slot};

const N: usize = 624;

/// `random.Random` of CPython: MT19937, and how its methods use it.
pub struct Mersenne {
    pub state: [u32; N],
    pub at: usize,
}

impl Mersenne {
    fn word(&mut self) -> u32 {
        if self.at >= N {
            for k in 0..N {
                let y = self.state[k] & 0x8000_0000 | self.state[(k + 1) % N] & 0x7FFF_FFFF;
                self.state[k] = self.state[(k + 397) % N] ^ y >> 1 ^ if y & 1 != 0 { 0x9908_B0DF } else { 0 };
            }
            self.at = 0;
        }
        let mut y = self.state[self.at];
        self.at += 1;
        y ^= y >> 11;
        y ^= y << 7 & 0x9D2C_5680;
        y ^= y << 15 & 0xEFC6_0000;
        y ^ y >> 18
    }

    fn random(&mut self) -> f64 {
        let (a, b) = (self.word() >> 5, self.word() >> 6);
        (a as f64 * 67108864.0 + b as f64) * (1.0 / 9007199254740992.0)
    }

    fn bits(&mut self, k: u32) -> u64 {
        if k <= 32 {
            return (self.word() >> (32 - k)) as u64;
        }
        let low = self.word() as u64;
        low | self.bits(k - 32) << 32
    }

    fn under(&mut self, n: u64) -> u64 {
        let k = 64 - n.leading_zeros();
        loop {
            let r = self.bits(k);
            if r < n {
                return r;
            }
        }
    }
}

/// Where the value of a symbol comes from
#[derive(Clone, Copy)]
pub enum Source {
    Gpr(usize),
    Ymm(usize),
    Flag(usize),
    Load(usize),
    Undefined,
}

/// `_aim`, as far as it depends on the instruction
pub struct Aim {
    pub memory: bool, // does it use memory through registers?
    pub step: u64,
    pub offset: u64,
    pub index: Option<(usize, u64)>, // register and scale
    pub base: Option<usize>,
}

pub struct Place {
    pub bytes: u64,
    pub align: u64,
    pub store: Option<Slot>, // what is written there, for a store
}

/// The addresses of `Machine` and of its page
pub struct Stub {
    pub code: usize,
    pub ctx: *mut u8,
    pub data: *mut u8,
}

pub const PAGE: usize = 4096;
const CTX: usize = 0x800;
const EDGE: [u64; 18] = [0, 1, 2, 15, 16, 31, 32, 0x7F, 0x80, 0xFF, 0x7FFF, 0x8000, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0x7FFFFFFFFFFFFFFF, 0x8000000000000000, 0xFFFFFFFFFFFFFFFF];
const LANES: [u8; 5] = [0, 1, 0x7F, 0x80, 0xFF];
const STATUS: [u32; 6] = [0, 2, 4, 6, 7, 11];

struct State {
    gpr: [u64; 16],
    ymm: [[u64; 4]; 16],
    flags: [u64; 6],
}

fn random_state(rng: &mut Mersenne) -> State {
    let mut s = State { gpr: [0; 16], ymm: [[0; 4]; 16], flags: [0; 6] };
    for x in &mut s.gpr {
        *x = if rng.random() < 0.4 { EDGE[rng.under(EDGE.len() as u64) as usize] } else { rng.bits(64) };
    }
    for x in &mut s.ymm {
        *x = std::array::from_fn(|_| rng.bits(64));
        if rng.random() < 0.3 {
            let bytes: [u8; 32] = std::array::from_fn(|_| LANES[rng.under(5) as usize]); // the highest one first
            *x = std::array::from_fn(|i| u64::from_be_bytes(bytes[24 - 8 * i..32 - 8 * i].try_into().unwrap()));
        }
    }
    for x in &mut s.flags {
        *x = rng.bits(1);
    }
    if rng.random() < 0.2 {
        s.ymm[1] = s.ymm[2];
    }
    s
}

unsafe extern "C" {
    fn pthread_sigmask(how: i32, set: *const [u64; 16], old: *mut [u64; 16]) -> i32;
}

/// While this lives, signals wait. The instruction that is tried has the page with the data as its stack, and there the kernel would put
/// the frame of a signal: 1500 bytes that no formula knows of. Those of a wrong access (SIGILL 4, SIGTRAP 5, SIGBUS 7, SIGFPE 8, SIGSEGV 11) stay.
struct Quiet([u64; 16]);

impl Quiet {
    fn new() -> Quiet {
        let (mut all, mut before) = ([!0u64; 16], [0u64; 16]);
        for signal in [4, 5, 7, 8, 11] {
            all[0] &= !(1 << (signal - 1));
        }
        unsafe { pthread_sigmask(0, &all, &mut before) }; // SIG_BLOCK
        Quiet(before)
    }
}

impl Drop for Quiet {
    fn drop(&mut self) {
        unsafe { pthread_sigmask(2, &self.0, std::ptr::null_mut()) }; // SIG_SETMASK
    }
}

pub struct Trial<'a> {
    pub addresses: &'a mut Program,
    pub places: Vec<(Slot, Place)>, // the loads, then the stores
    pub address_inputs: Vec<(Slot, Source)>,
    pub results: &'a mut Program,
    pub outputs: Vec<Slot>, // 16 registers, 16 vectors, 6 flags
    pub result_inputs: Vec<(Slot, Source)>,
    pub undefined: bool,
    pub aim: Aim,
    pub stub: Stub,
}

impl Trial<'_> {
    /// How many of the `trials` agree before one does not. The generator is where it was after those.
    pub unsafe fn run(&mut self, rng: &mut Mersenne, trials: usize) -> usize {
        let _quiet = Quiet::new();
        for done in 0..trials {
            let before = (rng.state, rng.at);
            if !unsafe { self.one(rng) } {
                (rng.state, rng.at) = before;
                return done;
            }
        }
        trials
    }

    fn give(program: &mut Program, inputs: &[(Slot, Source)], s: &State, loads: &[[u64; 4]], fill: u64) {
        for &(slot, from) in inputs {
            let v: [u64; 4] = match from {
                Source::Gpr(i) => [s.gpr[i], 0, 0, 0],
                Source::Ymm(i) => s.ymm[i],
                Source::Flag(i) => [s.flags[i], 0, 0, 0],
                Source::Load(i) => loads[i],
                Source::Undefined => [fill; 4],
            };
            let n = crate::eval::limbs(slot.bits);
            let mut v = v[..n].to_vec();
            if slot.bits % 64 != 0 {
                v[n - 1] &= (1 << (slot.bits % 64)) - 1;
            }
            program.set(0, slot, &v);
        }
    }

    unsafe fn one(&mut self, rng: &mut Mersenne) -> bool {
        let base = self.stub.data as u64;
        let mut s = random_state(rng);
        s.gpr[4] = base + 2048 + 8 * rng.under(64);
        if self.aim.memory {
            let target = base + 1024 + self.aim.step * rng.under(64);
            let mut offset = self.aim.offset;
            if let Some((i, scale)) = self.aim.index {
                s.gpr[i] = rng.under(512);
                offset = offset.wrapping_add(s.gpr[i] * scale);
            }
            if let Some(i) = self.aim.base {
                s.gpr[i] = target.wrapping_sub(offset);
            }
        }
        let mut memory = [0u8; PAGE];
        for x in memory.chunks_exact_mut(4) {
            x.copy_from_slice(&rng.word().to_le_bytes());
        }
        // what the formulas say
        Self::give(self.addresses, &self.address_inputs, &s, &[], 0);
        self.addresses.run(0);
        let (mut loads, mut at) = (vec![], vec![]);
        for (slot, p) in &self.places {
            let x = self.addresses.get(0, *slot);
            if x[1..].iter().any(|&v| v != 0) || x[0] % p.align != 0 || x[0] < base || x[0] - base > PAGE as u64 - p.bytes {
                return false;
            }
            let from = (x[0] - base) as usize;
            at.push(from);
            if p.store.is_none() {
                let mut v = [0u8; 32];
                v[..p.bytes as usize].copy_from_slice(&memory[from..from + p.bytes as usize]);
                loads.push(std::array::from_fn(|i| u64::from_le_bytes(v[8 * i..8 * i + 8].try_into().unwrap())));
            }
        }
        let read = |program: &Program, slot: &Slot| { let mut v = [0u64; 4]; let x = program.get(0, *slot); v[..x.len()].copy_from_slice(x); v };
        let mut want: Vec<([u64; 4], [u64; 4])> = vec![]; // values, and which bits differ between the two fillings
        Self::give(self.results, &self.result_inputs, &s, &loads, 0);
        self.results.run(0);
        for o in &self.outputs {
            want.push((read(self.results, o), [0; 4]));
        }
        let mut after = memory;
        for ((_, p), &to) in self.places.iter().zip(&at) {
            if let Some(slot) = &p.store {
                let v: Vec<u8> = self.results.get(0, *slot).iter().flat_map(|x| x.to_le_bytes()).collect();
                after[to..to + p.bytes as usize].copy_from_slice(&v[..p.bytes as usize]);
            }
        }
        if self.undefined {
            Self::give(self.results, &self.result_inputs, &s, &loads, !0);
            self.results.run(0);
            for (o, w) in self.outputs.iter().zip(&mut want) {
                let other = read(self.results, o);
                w.1 = std::array::from_fn(|i| w.0[i] ^ other[i]);
            }
        }
        // what the processor does
        let mut block = [0u8; CTX];
        for (i, x) in s.gpr.iter().enumerate() {
            block[8 * i..8 * i + 8].copy_from_slice(&x.to_le_bytes());
        }
        for (i, x) in s.ymm.iter().flatten().enumerate() {
            block[0x100 + 8 * i..0x108 + 8 * i].copy_from_slice(&x.to_le_bytes());
        }
        let word = 0x202 | s.flags.iter().zip(STATUS).map(|(f, at)| f << at).sum::<u64>();
        block[0x300..0x308].copy_from_slice(&word.to_le_bytes());
        unsafe {
            std::ptr::copy_nonoverlapping(block.as_ptr(), self.stub.ctx, CTX);
            std::ptr::copy_nonoverlapping(memory.as_ptr(), self.stub.data, PAGE);
            std::mem::transmute::<usize, extern "C" fn()>(self.stub.code)();
            std::ptr::copy_nonoverlapping(self.stub.ctx, block.as_mut_ptr(), CTX);
            std::ptr::copy_nonoverlapping(self.stub.data, memory.as_mut_ptr(), PAGE);
        }
        let word_at = |at: usize| u64::from_le_bytes(block[at..at + 8].try_into().unwrap());
        let flags = word_at(0x700);
        for (i, (v, unknown)) in want.iter().enumerate() {
            let got: [u64; 4] = match i {
                0..16 => [word_at(0x400 + 8 * i), 0, 0, 0],
                16..32 => std::array::from_fn(|k| word_at(0x500 + 32 * (i - 16) + 8 * k)),
                _ => [flags >> STATUS[i - 32] & 1, 0, 0, 0],
            };
            if (0..4).any(|k| (got[k] ^ v[k]) & !unknown[k] != 0) {
                return false;
            }
        }
        memory == after
    }
}

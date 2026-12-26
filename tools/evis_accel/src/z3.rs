//! The functions of libz3 that are called from here, taken from the libz3 that the Python binding has loaded already. So a term here and a term there are
//! the same pointer into the same context, and what is built from equal parts is not only equal but the same node.
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::sync::OnceLock;

pub type P = *mut c_void;

#[repr(C)]
struct Found {
    file: *const c_char,
    base: P,
    name: *const c_char,
    address: P,
}

unsafe extern "C" {
    fn dlsym(handle: P, name: *const c_char) -> P;
    fn dladdr(address: P, out: *mut Found) -> c_int;
    fn dlopen(file: *const c_char, flags: c_int) -> P;
}

/// The library that `Z3_mk_bvadd` at this address is in. It is loaded, and stays so.
unsafe fn library_of(bvadd: P) -> Result<P, String> {
    let mut found = Found { file: std::ptr::null(), base: std::ptr::null_mut(), name: std::ptr::null(), address: std::ptr::null_mut() };
    unsafe {
        if dladdr(bvadd, &mut found) == 0 || found.file.is_null() {
            return Err("nobody knows where this libz3 is from".into());
        }
        let handle = dlopen(found.file, 2 | 4); // RTLD_NOW | RTLD_NOLOAD
        if handle.is_null() || dlsym(handle, c"Z3_mk_bvadd".as_ptr()) != bvadd {
            return Err("there is another libz3 than that of the binding".into());
        }
        Ok(handle)
    }
}

macro_rules! api {
    ($($name:ident($($t:ty),*) -> $r:ty;)*) => {
        #[allow(non_snake_case)]
        pub struct Api { $(pub $name: unsafe extern "C" fn($($t),*) -> $r,)* }
        impl Api {
            unsafe fn load(handle: P) -> Result<Api, &'static str> {
                unsafe { Ok(Api { $($name: {
                    let p = dlsym(handle, concat!(stringify!($name), "\0").as_ptr().cast());
                    if p.is_null() { return Err(concat!("libz3 has no ", stringify!($name))); }
                    std::mem::transmute::<P, unsafe extern "C" fn($($t),*) -> $r>(p)
                },)* }) }
            }
        }
    };
}

api! {
    Z3_inc_ref(P, P) -> ();
    Z3_dec_ref(P, P) -> ();
    Z3_get_error_code(P) -> c_int;
    Z3_get_ast_id(P, P) -> c_uint;
    Z3_get_ast_kind(P, P) -> c_int;
    Z3_is_numeral_ast(P, P) -> bool;
    Z3_get_sort(P, P) -> P;
    Z3_get_sort_kind(P, P) -> c_int;
    Z3_get_bv_sort_size(P, P) -> c_uint;
    Z3_get_array_arity(P, P) -> c_uint;
    Z3_get_array_sort_domain(P, P) -> P;
    Z3_get_array_sort_range(P, P) -> P;
    Z3_get_app_decl(P, P) -> P;
    Z3_get_app_num_args(P, P) -> c_uint;
    Z3_get_app_arg(P, P, c_uint) -> P;
    Z3_get_decl_kind(P, P) -> c_int;
    Z3_get_decl_name(P, P) -> P;
    Z3_get_decl_num_parameters(P, P) -> c_uint;
    Z3_get_decl_parameter_kind(P, P, c_uint) -> c_int;
    Z3_get_decl_int_parameter(P, P, c_uint) -> c_int;
    Z3_get_symbol_kind(P, P) -> c_int;
    Z3_get_symbol_int(P, P) -> c_int;
    Z3_get_symbol_string(P, P) -> *const c_char;
    Z3_get_numeral_string(P, P) -> *const c_char;
    Z3_get_numeral_uint64(P, P, *mut u64) -> bool;
    Z3_mk_bv_sort(P, c_uint) -> P;
    Z3_mk_unsigned_int64(P, u64, P) -> P;
    Z3_mk_numeral(P, *const c_char, P) -> P;
    Z3_mk_extract(P, c_uint, c_uint, P) -> P;
    Z3_mk_concat(P, P, P) -> P;
    Z3_mk_zero_ext(P, c_uint, P) -> P;
    Z3_mk_sign_ext(P, c_uint, P) -> P;
    Z3_mk_ite(P, P, P, P) -> P;
    Z3_mk_eq(P, P, P) -> P;
    Z3_mk_and(P, c_uint, *const P) -> P;
    Z3_mk_bvnot(P, P) -> P;
    Z3_mk_bvadd(P, P, P) -> P;
    Z3_mk_bvsub(P, P, P) -> P;
    Z3_mk_bvmul(P, P, P) -> P;
    Z3_mk_bvand(P, P, P) -> P;
    Z3_mk_bvor(P, P, P) -> P;
    Z3_mk_bvxor(P, P, P) -> P;
    Z3_mk_bvshl(P, P, P) -> P;
    Z3_mk_bvlshr(P, P, P) -> P;
    Z3_mk_bvashr(P, P, P) -> P;
}

/// The maker of an operator with two operands
pub type Mk = unsafe extern "C" fn(P, P, P) -> P;

macro_rules! kinds {
    ($($name:ident),*) => {
        /// The operators that are known here, numbered in the order in which `setup` gets their numbers in libz3 from the binding.
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        #[repr(u8)]
        #[allow(non_camel_case_types, clippy::upper_case_acronyms)]
        pub enum Op { Other, $($name),* }
        const ALL: &[Op] = &[$(Op::$name),*];
    };
}
kinds!(
    TRUE, FALSE, EQ, DISTINCT, ITE, AND, OR, IFF, XOR, NOT, IMPLIES, BNUM, BNEG, BADD, BSUB, BMUL, BUDIV, BUREM, ULEQ, SLEQ, UGEQ, SGEQ, ULT, SLT, UGT, SGT, BAND, BOR, BNOT, BXOR, CONCAT,
    SIGN_EXT, ZERO_EXT, EXTRACT, BSHL, BLSHR, BASHR, UNINTERPRETED, SELECT, STORE
);

pub struct Known {
    pub api: Api,
    ops: Vec<Op>, // by the number in libz3
    pub bool_sort: c_int,
    pub bv_sort: c_int,
    pub array_sort: c_int,
    pub numeral_ast: c_int,
    pub app_ast: c_int,
    pub int_symbol: c_int,
    pub int_parameter: c_int,
}
unsafe impl Sync for Known {}
unsafe impl Send for Known {}

static KNOWN: OnceLock<Known> = OnceLock::new();

/// `bvadd`: the address of `Z3_mk_bvadd` for the binding. `kinds`: the numbers of the operators in the order above. `more`: Z3_BOOL_SORT, Z3_BV_SORT, Z3_ARRAY_SORT, Z3_NUMERAL_AST, Z3_APP_AST, Z3_INT_SYMBOL, Z3_PARAMETER_INT
pub unsafe fn setup(bvadd: P, kinds: &[usize], more: &[c_int]) -> Result<(), String> {
    if kinds.len() != ALL.len() || more.len() != 7 {
        return Err("the numbers of the operators are not the ones that are asked for".into());
    }
    let mut ops = vec![Op::Other; kinds.iter().max().unwrap() + 1];
    for (&k, &op) in kinds.iter().zip(ALL) {
        ops[k] = op;
    }
    let api = unsafe { Api::load(library_of(bvadd)?) }?;
    let _ = KNOWN.set(Known { api, ops, bool_sort: more[0], bv_sort: more[1], array_sort: more[2], numeral_ast: more[3], app_ast: more[4], int_symbol: more[5], int_parameter: more[6] });
    Ok(())
}

#[inline]
pub fn known() -> &'static Known {
    KNOWN.get().expect("setup was not called")
}

#[inline]
pub fn api() -> &'static Api {
    &known().api
}

/// A term with a reference of its own.
pub struct Term {
    pub ctx: P,
    pub a: P,
}

impl Term {
    #[inline]
    pub unsafe fn new(ctx: P, a: P) -> Term {
        unsafe { (api().Z3_inc_ref)(ctx, a) };
        Term { ctx, a }
    }
}

impl Clone for Term {
    fn clone(&self) -> Term {
        unsafe { Term::new(self.ctx, self.a) }
    }
}

impl Drop for Term {
    fn drop(&mut self) {
        unsafe { (api().Z3_dec_ref)(self.ctx, self.a) }
    }
}

#[inline]
pub unsafe fn op_of(ctx: P, a: P) -> Op {
    let k = known();
    let kind = unsafe { (k.api.Z3_get_decl_kind)(ctx, (k.api.Z3_get_app_decl)(ctx, a)) };
    k.ops.get(kind as usize).copied().unwrap_or(Op::Other)
}

/// Is it an operator with its operands, or a number? Not so are quantifiers and the variables in them.
#[inline]
pub unsafe fn is_app(ctx: P, a: P) -> bool {
    let kind = unsafe { (api().Z3_get_ast_kind)(ctx, a) };
    kind == known().app_ast || kind == known().numeral_ast
}

/// Bits of a term that is a bit vector
#[inline]
pub unsafe fn size(ctx: P, a: P) -> u32 {
    unsafe { (api().Z3_get_bv_sort_size)(ctx, (api().Z3_get_sort)(ctx, a)) }
}

pub unsafe fn parameter(ctx: P, a: P, i: u32) -> u32 {
    unsafe { (api().Z3_get_decl_int_parameter)(ctx, (api().Z3_get_app_decl)(ctx, a), i) as u32 }
}

pub unsafe fn text(s: *const c_char) -> Vec<u8> {
    unsafe { CStr::from_ptr(s) }.to_bytes().to_vec()
}

/// As `FuncDeclRef.name` says it. None if that is not one line of plain ASCII.
pub unsafe fn decl_name(ctx: P, decl: P) -> Option<Vec<u8>> {
    let z = api();
    unsafe {
        let symbol = (z.Z3_get_decl_name)(ctx, decl);
        if (z.Z3_get_symbol_kind)(ctx, symbol) == known().int_symbol {
            return Some(format!("k!{}", (z.Z3_get_symbol_int)(ctx, symbol)).into_bytes());
        }
        let name = text((z.Z3_get_symbol_string)(ctx, symbol));
        (name.is_ascii() && !name.contains(&b'\n')).then_some(name)
    }
}

/// A number of this many bits. `limbs`: the lowest 64 bits first
pub unsafe fn number(ctx: P, limbs: &[u64], bits: u32) -> Term {
    let z = api();
    unsafe {
        let sort = Term::new(ctx, (z.Z3_mk_bv_sort)(ctx, bits));
        if limbs.iter().skip(1).all(|&x| x == 0) {
            return Term::new(ctx, (z.Z3_mk_unsigned_int64)(ctx, limbs[0], sort.a));
        }
        let mut s = decimal(limbs);
        s.push(0);
        Term::new(ctx, (z.Z3_mk_numeral)(ctx, s.as_ptr().cast(), sort.a))
    }
}

/// The value of a number, in as many limbs as its bits need
pub unsafe fn value(ctx: P, a: P, bits: u32) -> Vec<u64> {
    let mut low = 0;
    unsafe {
        let mut out = if bits <= 64 && (api().Z3_get_numeral_uint64)(ctx, a, &mut low) { vec![low] } else { limbs_of(&text((api().Z3_get_numeral_string)(ctx, a))) };
        out.resize(crate::eval::limbs(bits), 0);
        out
    }
}

const CHUNK: u64 = 10_000_000_000_000_000_000; // 10^19

fn decimal(limbs: &[u64]) -> Vec<u8> {
    let (mut rest, mut chunks) = (limbs.to_vec(), vec![]);
    while rest.iter().any(|&x| x != 0) {
        let mut carry = 0u128;
        for x in rest.iter_mut().rev() {
            let v = carry << 64 | *x as u128;
            *x = (v / CHUNK as u128) as u64;
            carry = v % CHUNK as u128;
        }
        chunks.push(carry as u64);
    }
    let mut out = chunks.pop().unwrap_or(0).to_string();
    for c in chunks.iter().rev() {
        out += &format!("{c:019}");
    }
    out.into_bytes()
}

fn limbs_of(decimal: &[u8]) -> Vec<u64> {
    let mut out: Vec<u64> = vec![0];
    for part in decimal.chunks(19) {
        let (mut carry, by) = (part.iter().fold(0u64, |v, c| 10 * v + (c - b'0') as u64) as u128, 10u64.pow(part.len() as u32) as u128);
        for x in out.iter_mut() {
            let v = *x as u128 * by + carry;
            *x = v as u64;
            carry = v >> 64;
        }
        if carry != 0 {
            out.push(carry as u64);
        }
    }
    out
}

/// `solver.extract`: bits hi..lo, looking through concatenation, zero extension and extraction. It makes the same calls in the same order.
pub unsafe fn extract(hi: u32, lo: u32, v: &Term) -> Term {
    let (z, ctx) = (api(), v.ctx);
    unsafe {
        let bits = size(ctx, v.a);
        if lo == 0 && hi == bits - 1 {
            return v.clone();
        }
        let inner = |i| Term::new(ctx, (z.Z3_get_app_arg)(ctx, v.a, i));
        if (z.Z3_is_numeral_ast)(ctx, v.a) {
            let mut out = vec![0; crate::eval::limbs(hi - lo + 1)];
            crate::eval::take(&value(ctx, v.a, bits), lo, hi - lo + 1, &mut out);
            return number(ctx, &out, hi - lo + 1);
        }
        match op_of(ctx, v.a) {
            Op::EXTRACT => {
                let base = parameter(ctx, v.a, 1);
                return extract(base + hi, base + lo, &inner(0));
            }
            Op::ZERO_EXT => {
                let x = inner(0);
                let n = size(ctx, x.a);
                if hi < n {
                    return extract(hi, lo, &x);
                }
                if lo >= n {
                    return number(ctx, &[0], hi - lo + 1);
                }
            }
            Op::CONCAT => {
                let (mut parts, mut at) = (vec![], 0);
                for i in (0..(z.Z3_get_app_num_args)(ctx, v.a)).rev() {
                    let child = inner(i);
                    let top = at + size(ctx, child.a) - 1;
                    if lo <= top && hi >= at {
                        parts.push(extract(hi.min(top) - at, lo.max(at) - at, &child));
                    }
                    at = top + 1;
                }
                return from_bytes(&parts);
            }
            _ => {}
        }
        Term::new(ctx, (z.Z3_mk_extract)(ctx, hi, lo, v.a))
    }
}

/// `solver.from_bytes`: parts[0] is the lowest one. The same chain of `concat` as `z3.Concat` makes.
pub unsafe fn from_bytes(parts: &[Term]) -> Term {
    let mut out = parts[parts.len() - 1].clone();
    for p in parts[..parts.len() - 1].iter().rev() {
        out = unsafe { Term::new(p.ctx, (api().Z3_mk_concat)(p.ctx, out.a, p.a)) };
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimals_come_back() {
        for limbs in [vec![0], vec![7], vec![u64::MAX, 1], vec![0, 0, 1], vec![CHUNK - 1, 5, u64::MAX, 3], vec![0; 4]] {
            let mut back = limbs_of(&decimal(&limbs));
            back.resize(limbs.len().max(back.len()), 0);
            assert_eq!(back[..limbs.len()], limbs[..]);
            assert!(back[limbs.len()..].iter().all(|&x| x == 0));
        }
        assert_eq!(decimal(&[0, 1]), b"18446744073709551616");
    }
}

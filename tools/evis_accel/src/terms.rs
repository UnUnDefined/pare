//! What z3-py does most often, without the detour over ctypes: the objects around terms, and the makers of terms. Each function here stands for one of z3-py (or of solver.py) and
//! makes the same calls of libz3 in the same order, so the nodes that come out have the same pointers and the same numbers. It only does the plain cases: operands of exactly these
//! classes, in one context, of one sort. For anything else, and whenever libz3 reports an error, it calls the function that it stands for with the same arguments.
use crate::eval::limbs;
use crate::py::{MethodDef, O, Py, Res, Seen, Stop, answer, attribute, big, context, is_int, list, main_context, number_of, raised, raw, seen, set_attribute, small, string, text_of, truth, type_of, world, wrap, wrap_as, wrap_bv,
    PyDescr_NewMethod, PyCFunction_NewEx, PyErr_Clear, PyObject_Vectorcall, PyTuple_Size, is_list_or_tuple, items};
use crate::z3::{self, Mk, Op, P, Term, api, known};
use std::ffi::c_char;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicPtr, Ordering};

type Function = unsafe extern "C" fn(O, *const O, isize, O) -> O;

macro_rules! instead_of {
    ($($name:ident = $python:literal ($this:ident, $args:ident) $body:block)*) => {
        #[allow(non_camel_case_types)]
        enum At { $($name,)* Count }
        static REFERENCE: [AtomicPtr<std::ffi::c_void>; At::Count as usize] = [const { AtomicPtr::new(null_mut()) }; At::Count as usize];
        $(unsafe extern "C" fn $name(this: O, args: *const O, n: isize, names: O) -> O {
            #[inline]
            unsafe fn inner($this: O, $args: &[O]) -> Res<Py> { unsafe { $body } }
            unsafe {
                if names.is_null() {
                    match inner(this, if n == 0 { &[] } else { std::slice::from_raw_parts(args, n as usize) }) {
                        Err(Stop::No) => PyErr_Clear(),
                        r => return answer(r),
                    }
                }
                reference(&REFERENCE[At::$name as usize], $python, this, args, n, names)
            }
        })*
        const TABLE: &[(&str, Function)] = &[$((concat!($python, "\0"), $name)),*];
    };
}

/// The function that is replaced, on the same arguments
#[cold]
unsafe fn reference(f: &AtomicPtr<std::ffi::c_void>, name: &str, this: O, args: *const O, n: isize, names: O) -> O {
    unsafe {
        let named = if names.is_null() { 0 } else { PyTuple_Size(names) };
        let mut all = if name.contains('.') { vec![this] } else { vec![] }; // a method
        let first = all.len();
        if n + named > 0 {
            all.extend(std::slice::from_raw_parts(args, (n + named) as usize));
        }
        PyObject_Vectorcall(f.load(Ordering::Relaxed), all.as_ptr(), first + n as usize, names)
    }
}

/// (name, the function that it replaces, the class that has it or None) -> what to put there
pub unsafe fn replacement(name: O, old: O, class: Option<O>) -> Res<Py> {
    unsafe {
        let name = text_of(name)?;
        let i = TABLE.iter().position(|(n, _)| n[..n.len() - 1].as_bytes() == name).ok_or_else(|| raised("no replacement for that"))?;
        REFERENCE[i].store(Py::also(old).give(), Ordering::Relaxed);
        let plain = TABLE[i].0.rfind('.').map_or(0, |at| at + 1);
        let def = Box::leak(Box::new(MethodDef { name: TABLE[i].0[plain..].as_ptr().cast::<c_char>(), function: TABLE[i].1 as P, flags: 0x82, doc: std::ptr::null() })); // METH_FASTCALL | METH_KEYWORDS
        match class {
            Some(c) => Py::own(PyDescr_NewMethod(c, def)),
            None => Py::own(PyCFunction_NewEx(def, null_mut(), string(b"evis_z3")?.0)),
        }
    }
}

/// What libz3 made, if it did not complain
#[inline]
unsafe fn made(ctx: P, a: P) -> Res<P> {
    if a.is_null() || unsafe { (api().Z3_get_error_code)(ctx) } != 0 { Err(Stop::No) } else { Ok(a) }
}

#[inline]
unsafe fn is_bv(o: O) -> bool {
    let c = unsafe { type_of(o) };
    c == world().bv || c == world().number
}

#[inline]
unsafe fn is_plain(o: O) -> bool {
    unsafe { is_bv(o) || type_of(o) == world().truth }
}

#[inline]
unsafe fn sort(t: &Seen) -> P {
    unsafe { (api().Z3_get_sort)(t.ctx, t.a) }
}

/// The other operand of `t`: a term of the same sort, or a number that fits, which becomes one
unsafe fn operand(t: &Seen, o: O) -> Res<Term> {
    unsafe {
        if is_plain(o) {
            let x = seen(o)?;
            return if x.ctx == t.ctx && sort(&x) == sort(t) { Ok(Term::new(x.ctx, x.a)) } else { Err(Stop::No) };
        }
        let s = sort(t);
        if !is_int(o) || (api().Z3_get_sort_kind)(t.ctx, s) != known().bv_sort {
            return Err(Stop::No);
        }
        let v = number_of(o, (api().Z3_get_bv_sort_size)(t.ctx, s))?;
        if v[1..].iter().any(|&x| x != 0) {
            return Err(Stop::No);
        }
        Ok(Term::new(t.ctx, made(t.ctx, (api().Z3_mk_unsigned_int64)(t.ctx, v[0], s))?))
    }
}

#[inline]
unsafe fn two(this: O, args: &[O], mk: Mk, class: O) -> Res<Py> {
    unsafe {
        if args.len() != 1 || !is_plain(this) {
            return Err(Stop::No);
        }
        let t = seen(this)?;
        let y = operand(&t, args[0])?;
        wrap(class, made(t.ctx, mk(t.ctx, t.a, y.a))?, t.ctx, t.owner.0)
    }
}

/// An operator on bit vectors
unsafe fn arithmetic(this: O, args: &[O], mk: Mk) -> Res<Py> {
    unsafe { if is_bv(this) { two(this, args, mk, world().bv) } else { Err(Stop::No) } }
}

unsafe fn nothing(args: &[O]) -> Res<()> {
    if args.is_empty() { Ok(()) } else { Err(Stop::No) }
}

/// `_to_expr_ref`, for truth values and bit vectors
unsafe fn class_of(ctx: P, a: P) -> Res<O> {
    let (z, k, w) = (api(), known(), world());
    unsafe {
        let kind = (z.Z3_get_ast_kind)(ctx, a);
        if kind != k.app_ast && kind != k.numeral_ast {
            return Err(Stop::No);
        }
        let sort = (z.Z3_get_sort_kind)(ctx, (z.Z3_get_sort)(ctx, a));
        if sort == k.bool_sort {
            Ok(w.truth)
        } else if sort == k.bv_sort {
            Ok(if kind == k.numeral_ast { w.number } else { w.bv })
        } else {
            Err(Stop::No)
        }
    }
}

unsafe fn argument(t: &Seen, i: u32) -> Res<Py> {
    unsafe {
        let a = (api().Z3_get_app_arg)(t.ctx, t.a, i);
        wrap(class_of(t.ctx, a)?, a, t.ctx, t.owner.0)
    }
}

/// A term that is an operator with its operands, or a number
unsafe fn app(this: O) -> Res<Seen> {
    unsafe {
        let t = seen(this)?;
        if z3::is_app(t.ctx, t.a) { Ok(t) } else { Err(Stop::No) }
    }
}

/// `z3.And(a, b)` and `z3.And([a, b])`
unsafe fn spread(args: &[O]) -> Res<Vec<Py>> {
    unsafe { if args.len() == 1 && is_list_or_tuple(args[0]) { items(args[0]) } else { Ok(args.iter().map(|&a| Py::also(a)).collect()) } }
}

unsafe fn concat(parts: &[Py]) -> Res<(Vec<Seen>, P)> {
    unsafe {
        let mut all = Vec::with_capacity(parts.len());
        for p in parts {
            if !is_bv(p.0) {
                return Err(Stop::No);
            }
            all.push(seen(p.0)?);
        }
        let ctx = all[0].ctx;
        if all.iter().any(|t| t.ctx != ctx) { Err(Stop::No) } else { Ok((all, ctx)) }
    }
}

unsafe fn is_kind(args: &[O], op: Op) -> Res<Py> {
    unsafe {
        if args.len() != 1 || !is_plain(args[0]) {
            return Err(Stop::No);
        }
        let t = seen(args[0])?;
        truth(z3::is_app(t.ctx, t.a) && z3::op_of(t.ctx, t.a) == op)
    }
}

instead_of! {
    // -- objects
    init = "AstRef.__init__"(this, x) {
        let w = world();
        if x.is_empty() || x.len() > 2 {
            return Err(Stop::No);
        }
        let class = type_of(x[0]);
        if class != w.ast_type && class != w.decl_type && class != w.sort_type {
            return Err(Stop::No);
        }
        let (ctx, owner) = if x.len() == 2 && type_of(x[1]) == w.context { (context(x[1])?, x[1]) } else if x.len() == 1 { main_context()? } else { return Err(Stop::No) };
        let a = raw(x[0]);
        if a.is_null() {
            return Err(Stop::No);
        }
        set_attribute(this, w.s_ast, x[0])?;
        set_attribute(this, w.s_ctx, owner)?;
        (api().Z3_inc_ref)(ctx, a);
        Ok(crate::py::none())
    }
    del = "AstRef.__del__"(this, x) {
        nothing(x)?;
        let w = world();
        let a = attribute(this, w.s_ast).map_err(|_| Stop::No)?;
        let class = type_of(a.0);
        if class != w.ast_type && class != w.decl_type && class != w.sort_type {
            return Err(Stop::No);
        }
        let owner = attribute(this, w.s_ctx).map_err(|_| Stop::No)?;
        let (ctx, a) = (context(owner.0)?, raw(a.0));
        if a.is_null() {
            return Err(Stop::No);
        }
        // first, so that nobody can give it back a second time
        set_attribute(this, w.s_ast, crate::py::none().0)?;
        (api().Z3_dec_ref)(ctx, a);
        Ok(crate::py::none())
    }
    to_expr = "_to_expr_ref"(_this, x) {
        if x.len() != 2 || type_of(x[0]) != world().ast_type {
            return Err(Stop::No);
        }
        let (ctx, a) = (context(x[1])?, raw(x[0]));
        if a.is_null() {
            return Err(Stop::No);
        }
        wrap_as(class_of(ctx, a)?, x[0], a, ctx, x[1])
    }
    id = "ExprRef.get_id"(this, x) {
        nothing(x)?;
        let t = seen(this)?;
        small((api().Z3_get_ast_id)(t.ctx, t.a) as i64)
    }
    children = "ExprRef.children"(this, x) {
        nothing(x)?;
        let t = app(this)?;
        list((0..(api().Z3_get_app_num_args)(t.ctx, t.a)).map(|i| argument(&t, i)).collect::<Res<Vec<_>>>()?)
    }
    arg = "ExprRef.arg"(this, x) {
        if x.len() != 1 || !is_int(x[0]) {
            return Err(Stop::No);
        }
        let (t, i) = (app(this)?, number_of(x[0], 32)?[0] as u32);
        if i < (api().Z3_get_app_num_args)(t.ctx, t.a) { argument(&t, i) } else { Err(Stop::No) }
    }
    num_args = "ExprRef.num_args"(this, x) {
        nothing(x)?;
        let t = app(this)?;
        small((api().Z3_get_app_num_args)(t.ctx, t.a) as i64)
    }
    decl = "ExprRef.decl"(this, x) {
        nothing(x)?;
        let t = app(this)?;
        let d = (api().Z3_get_app_decl)(t.ctx, t.a);
        let w = world();
        wrap_as(w.decl, crate::py::pointer(w.decl_type, d)?.0, d, t.ctx, t.owner.0)
    }
    expr_kind = "ExprRef.kind"(this, x) {
        nothing(x)?;
        let t = app(this)?;
        small((api().Z3_get_decl_kind)(t.ctx, (api().Z3_get_app_decl)(t.ctx, t.a)) as i64)
    }
    decl_kind = "FuncDeclRef.kind"(this, x) {
        nothing(x)?;
        let w = world();
        let (d, owner) = (attribute(this, w.s_ast)?, attribute(this, w.s_ctx)?);
        if type_of(d.0) != w.decl_type || raw(d.0).is_null() {
            return Err(Stop::No);
        }
        small((api().Z3_get_decl_kind)(context(owner.0)?, raw(d.0)) as i64)
    }
    size = "BitVecRef.size"(this, x) {
        nothing(x)?;
        let t = seen(this)?;
        small(z3::size(t.ctx, t.a) as i64)
    }
    as_long = "BitVecNumRef.as_long"(this, x) {
        nothing(x)?;
        let t = seen(this)?;
        if !(api().Z3_is_numeral_ast)(t.ctx, t.a) {
            return Err(Stop::No);
        }
        big(&z3::value(t.ctx, t.a, z3::size(t.ctx, t.a)))
    }

    // -- questions
    is_bv_value = "is_bv_value"(_this, x) {
        if x.len() != 1 || !is_plain(x[0]) {
            return Err(Stop::No);
        }
        let t = seen(x[0])?;
        truth(is_bv(x[0]) && (api().Z3_is_numeral_ast)(t.ctx, t.a))
    }
    is_true = "is_true"(_this, x) { is_kind(x, Op::TRUE) }
    is_false = "is_false"(_this, x) { is_kind(x, Op::FALSE) }
    is_same = "eq"(_this, x) {
        if x.len() != 2 || !is_plain(x[0]) || !is_plain(x[1]) {
            return Err(Stop::No);
        }
        let (a, b) = (seen(x[0])?, seen(x[1])?);
        if a.ctx == b.ctx { truth(a.a == b.a) } else { Err(Stop::No) }
    }

    // -- operators
    equal = "ExprRef.__eq__"(this, x) { two(this, x, api().Z3_mk_eq, world().truth) }
    xor = "BitVecRef.__xor__"(this, x) { arithmetic(this, x, api().Z3_mk_bvxor) }
    and = "BitVecRef.__and__"(this, x) { arithmetic(this, x, api().Z3_mk_bvand) }
    or = "BitVecRef.__or__"(this, x) { arithmetic(this, x, api().Z3_mk_bvor) }
    add = "BitVecRef.__add__"(this, x) { arithmetic(this, x, api().Z3_mk_bvadd) }
    sub = "BitVecRef.__sub__"(this, x) { arithmetic(this, x, api().Z3_mk_bvsub) }
    mul = "BitVecRef.__mul__"(this, x) { arithmetic(this, x, api().Z3_mk_bvmul) }
    shl = "BitVecRef.__lshift__"(this, x) { arithmetic(this, x, api().Z3_mk_bvshl) }
    ashr = "BitVecRef.__rshift__"(this, x) { arithmetic(this, x, api().Z3_mk_bvashr) }
    lshr = "LShR"(_this, x) { if x.len() == 2 { arithmetic(x[0], &x[1..], api().Z3_mk_bvlshr) } else { Err(Stop::No) } }
    not = "BitVecRef.__invert__"(this, x) {
        nothing(x)?;
        if !is_bv(this) {
            return Err(Stop::No);
        }
        let t = seen(this)?;
        wrap(world().bv, made(t.ctx, (api().Z3_mk_bvnot)(t.ctx, t.a))?, t.ctx, t.owner.0)
    }
    all = "And"(_this, x) {
        let parts = spread(x)?;
        let Some(first) = parts.first() else { return Err(Stop::No) };
        if parts.iter().any(|p| type_of(p.0) != world().truth) {
            return Err(Stop::No);
        }
        let (first, mut terms) = (seen(first.0)?, Vec::with_capacity(parts.len()));
        for p in &parts {
            let t = seen(p.0)?;
            if t.ctx != first.ctx {
                return Err(Stop::No);
            }
            terms.push(t.a);
        }
        wrap(world().truth, made(first.ctx, (api().Z3_mk_and)(first.ctx, terms.len() as u32, terms.as_ptr()))?, first.ctx, first.owner.0)
    }
    ite = "If"(_this, x) {
        if x.len() != 3 || type_of(x[0]) != world().truth || !is_plain(x[1]) || !is_plain(x[2]) {
            return Err(Stop::No);
        }
        let (c, a, b) = (seen(x[0])?, seen(x[1])?, seen(x[2])?);
        if c.ctx != a.ctx || c.ctx != b.ctx || sort(&a) != sort(&b) {
            return Err(Stop::No);
        }
        let out = made(c.ctx, (api().Z3_mk_ite)(c.ctx, c.a, a.a, b.a))?;
        wrap(class_of(c.ctx, out)?, out, c.ctx, c.owner.0)
    }
    concat_all = "Concat"(_this, x) {
        let parts = spread(x)?;
        if parts.len() < 2 {
            return Err(Stop::No);
        }
        let (all, ctx) = concat(&parts)?;
        let mut out = Term::new(ctx, all[0].a);
        for t in &all[1..] {
            out = Term::new(ctx, made(ctx, (api().Z3_mk_concat)(ctx, out.a, t.a))?);
        }
        wrap(world().bv, out.a, ctx, all[0].owner.0)
    }
    slice = "Extract"(_this, x) {
        if x.len() != 3 || !is_int(x[0]) || !is_int(x[1]) || !is_bv(x[2]) {
            return Err(Stop::No);
        }
        let (hi, lo, t) = (number_of(x[0], 31)?[0], number_of(x[1], 31)?[0], seen(x[2])?);
        if lo > hi || hi >= z3::size(t.ctx, t.a) as u64 {
            return Err(Stop::No);
        }
        wrap(world().bv, made(t.ctx, (api().Z3_mk_extract)(t.ctx, hi as u32, lo as u32, t.a))?, t.ctx, t.owner.0)
    }
    sign = "SignExt"(_this, x) { longer(x, api().Z3_mk_sign_ext) }
    zero = "ZeroExt"(_this, x) { longer(x, api().Z3_mk_zero_ext) }
    value = "BitVecVal"(_this, x) {
        if x.len() != 2 || !is_int(x[0]) || !is_int(x[1]) {
            return Err(Stop::No);
        }
        let bits = number_of(x[1], 20)?[0] as u32;
        if bits == 0 {
            return Err(Stop::No);
        }
        let v = number_of(x[0], bits)?;
        let (ctx, owner) = main_context()?;
        let out = z3::number(ctx, &v, bits);
        wrap(world().number, made(ctx, out.a)?, ctx, owner)
    }

    // -- of solver.py
    bv = "bv"(_this, x) {
        let bits = if x.len() == 1 { 64 } else if x.len() == 2 && is_int(x[1]) { number_of(x[1], 20)?[0] as u32 } else { return Err(Stop::No) };
        if bits == 0 || !is_int(x[0]) {
            return Err(Stop::No);
        }
        // more than its bits, and negative ones as they go on to the left: then cut
        let v = crate::py::cut(x[0], limbs(bits) + 1)?;
        let mut kept = vec![0; limbs(bits)];
        crate::eval::take(&v, 0, bits, &mut kept);
        let (ctx, owner) = main_context()?;
        let out = z3::number(ctx, &kept, bits);
        wrap(world().number, made(ctx, out.a)?, ctx, owner)
    }
    extract = "extract"(_this, x) {
        if x.len() != 3 || !is_int(x[0]) || !is_int(x[1]) || !is_bv(x[2]) {
            return Err(Stop::No);
        }
        let (hi, lo, t) = (number_of(x[0], 31)?[0] as u32, number_of(x[1], 31)?[0] as u32, seen(x[2])?);
        cut_out(hi, lo, &t, x[2])
    }
    byte_of = "byte_of"(_this, x) {
        if x.len() != 2 || !is_bv(x[0]) || !is_int(x[1]) {
            return Err(Stop::No);
        }
        let (i, t) = (number_of(x[1], 24)?[0] as u32, seen(x[0])?);
        cut_out(8 * i + 7, 8 * i, &t, x[0])
    }
    from_bytes = "from_bytes"(_this, x) {
        if x.len() != 1 || !is_list_or_tuple(x[0]) {
            return Err(Stop::No);
        }
        let parts = items(x[0])?;
        if parts.len() < 2 {
            return Err(Stop::No);
        }
        let (all, ctx) = concat(&parts)?;
        let terms: Vec<Term> = all.iter().map(|t| Term::new(ctx, t.a)).collect();
        let out = z3::from_bytes(&terms);
        wrap(world().bv, made(ctx, out.a)?, ctx, all[all.len() - 1].owner.0)
    }
}

unsafe fn longer(x: &[O], mk: unsafe extern "C" fn(P, std::ffi::c_uint, P) -> P) -> Res<Py> {
    unsafe {
        if x.len() != 2 || !is_int(x[0]) || !is_bv(x[1]) {
            return Err(Stop::No);
        }
        let (n, t) = (number_of(x[0], 20)?[0] as u32, seen(x[1])?);
        wrap(world().bv, made(t.ctx, mk(t.ctx, n, t.a))?, t.ctx, t.owner.0)
    }
}

/// Bits hi..lo of `t`, which is the object `o`
unsafe fn cut_out(hi: u32, lo: u32, t: &Seen, o: O) -> Res<Py> {
    unsafe {
        let bits = z3::size(t.ctx, t.a);
        if hi < lo || hi >= bits {
            return Err(Stop::No);
        }
        if lo == 0 && hi == bits - 1 {
            return Ok(Py::also(o));
        }
        let out = z3::extract(hi, lo, &Term::new(t.ctx, t.a));
        wrap_bv(made(t.ctx, out.a)?, t.ctx, t.owner.0)
    }
}

pub unsafe fn names() -> Res<Py> {
    unsafe { list(TABLE.iter().map(|(n, _)| string(&n.as_bytes()[..n.len() - 1])).collect::<Res<Vec<_>>>()?) }
}

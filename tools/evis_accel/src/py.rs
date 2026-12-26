//! The module `evis_z3` of Python 3.12, which tools/pare_x86_core/smt_emit.py loads from this library. No crates: the few functions of the interpreter that are needed are
//! declared here. Every function either does what the Python that it stands for does, or gives None, and then that Python does it.
use crate::cpu::{Aim, Mersenne, Place, Source, Stub, Trial};
use crate::dag::{Affine, Dag, Printer, Symbols};
use crate::eval::{Program, Slot, limbs};
use crate::z3::{self, P, api, known};
use std::ffi::{CStr, c_char, c_int, c_long, c_void};
use std::sync::OnceLock;

pub type O = *mut c_void;

unsafe extern "C" {
    static PyLong_Type: c_void;
    static PyBool_Type: c_void;
    static PyList_Type: c_void;
    static PyTuple_Type: c_void;
    static _Py_NoneStruct: c_void;
    static _Py_TrueStruct: c_void;
    static _Py_FalseStruct: c_void;
    static PyExc_RuntimeError: O;
    static PyExc_ValueError: O;
    fn Py_IncRef(o: O);
    fn Py_DecRef(o: O);
    fn PyErr_SetString(kind: O, text: *const c_char);
    pub fn PyErr_Clear();
    fn PyModule_Create2(def: *mut ModuleDef, version: c_int) -> O;
    fn PyModule_AddStringConstant(m: O, name: *const c_char, value: *const c_char) -> c_int;
    fn PyObject_GetAttr(o: O, name: O) -> O;
    fn PyObject_SetAttr(o: O, name: O, v: O) -> c_int;
    fn PyObject_GetItem(o: O, key: O) -> O;
    pub fn PyObject_Vectorcall(f: O, args: *const O, n: usize, names: O) -> O;
    fn PyObject_IsTrue(o: O) -> c_int;
    fn PyDict_GetItemWithError(d: O, key: O) -> O;
    fn PyUnicode_InternFromString(s: *const c_char) -> O;
    fn PyUnicode_FromStringAndSize(s: *const c_char, n: isize) -> O;
    fn PyLong_FromUnsignedLongLong(x: u64) -> O;
    fn PyLong_FromLong(x: c_long) -> O;
    fn PyLong_AsVoidPtr(o: O) -> P;
    fn PyLong_AsLong(o: O) -> c_long;
    fn PyLong_AsUnsignedLongLong(o: O) -> u64;
    fn _PyLong_FromByteArray(bytes: *const u8, n: usize, little: c_int, signed: c_int) -> O;
    fn _PyLong_AsByteArray(o: O, bytes: *mut u8, n: usize, little: c_int, signed: c_int) -> c_int;
    fn PyErr_Occurred() -> O;
    fn PySequence_Size(o: O) -> isize;
    fn PySequence_GetItem(o: O, i: isize) -> O;
    fn PyList_New(n: isize) -> O;
    fn PyList_SetItem(l: O, i: isize, v: O) -> c_int;
    fn PyTuple_New(n: isize) -> O;
    fn PyTuple_SetItem(l: O, i: isize, v: O) -> c_int;
    pub fn PyTuple_Size(t: O) -> isize;
    fn PyUnicode_AsUTF8AndSize(o: O, n: *mut isize) -> *const c_char;
    pub fn PyDescr_NewMethod(class: O, def: *mut MethodDef) -> O;
    pub fn PyCFunction_NewEx(def: *mut MethodDef, this: O, module: O) -> O;
    fn PyFrozenSet_New(from: O) -> O;
    fn PyCapsule_New(p: P, name: *const c_char, free: unsafe extern "C" fn(O)) -> O;
    fn PyCapsule_GetPointer(o: O, name: *const c_char) -> P;
    fn PyType_GetSlot(t: O, slot: c_int) -> P;
}

/// Why there is no answer
pub enum Stop {
    Raised, // an exception of Python is set
    No,     // Python has to do it
}
impl From<crate::dag::Unsupported> for Stop {
    fn from(_: crate::dag::Unsupported) -> Stop {
        Stop::No
    }
}
impl From<crate::eval::NoMeaning> for Stop {
    fn from(_: crate::eval::NoMeaning) -> Stop {
        Stop::No
    }
}
pub type Res<T> = Result<T, Stop>;

/// A reference to an object that is given back when this goes
pub struct Py(pub O);
impl Drop for Py {
    fn drop(&mut self) {
        unsafe { Py_DecRef(self.0) }
    }
}
impl Py {
    pub unsafe fn own(o: O) -> Res<Py> {
        if o.is_null() { Err(Stop::Raised) } else { Ok(Py(o)) }
    }
    pub unsafe fn also(o: O) -> Py {
        unsafe { Py_IncRef(o) };
        Py(o)
    }
    pub fn give(self) -> O {
        let o = self.0;
        std::mem::forget(self);
        o
    }
}

pub fn none() -> Py {
    unsafe { Py::also(&raw const _Py_NoneStruct as O) }
}

pub fn raised(text: &str) -> Stop {
    let text = [text.as_bytes(), b"\0"].concat();
    unsafe { PyErr_SetString(PyExc_RuntimeError, text.as_ptr().cast()) };
    Stop::Raised
}

#[inline]
pub unsafe fn type_of(o: O) -> O {
    unsafe { *(o as *const O).add(1) }
}

// -- what is known about the binding ------------------------------------------------------------------------------------------

pub struct World {
    pub ast_type: O,
    pub context_pointer: O, // the type of Context.ctx
    pub context: O,
    pub decl_type: O,
    pub sort_type: O,
    pub decl: O,
    pub bv: O,
    pub number: O,
    pub truth: O,
    pub new: unsafe extern "C" fn(O, O, O) -> O, // object.__new__, as these types have it
    pub new_pointer: unsafe extern "C" fn(O, O, O) -> O, // the same for `Ast` and its like
    pub empty: O,
    pub globals: O, // of z3.z3
    pub s_ast: O,
    pub s_ctx: O,
    pub s_main: O,
}
unsafe impl Sync for World {}
unsafe impl Send for World {}
static WORLD: OnceLock<World> = OnceLock::new();

#[inline]
pub fn world() -> &'static World {
    WORLD.get().expect("setup was not called")
}

/// The pointer in an object of ctypes that is one: it has the address of its contents behind the header. `setup` tries that on an object whose pointer it knows.
#[inline]
pub unsafe fn raw(o: O) -> P {
    unsafe { **(o as *const *const P).add(2) }
}

#[inline]
pub unsafe fn attribute(o: O, name: O) -> Res<Py> {
    unsafe { Py::own(PyObject_GetAttr(o, name)) }
}

/// The context that an object of class Context stands for
#[inline]
pub unsafe fn context(o: O) -> Res<P> {
    let w = world();
    unsafe {
        if type_of(o) != w.context {
            return Err(Stop::No);
        }
        let c = attribute(o, w.s_ctx)?;
        if type_of(c.0) != w.context_pointer {
            return Err(Stop::No);
        }
        let c = raw(c.0);
        if c.is_null() { Err(Stop::No) } else { Ok(c) }
    }
}

/// A term of Python, which has to stay alive while this is used
pub struct Seen {
    pub a: P,
    pub ctx: P,
    pub owner: Py,
}

#[inline]
pub unsafe fn seen(o: O) -> Res<Seen> {
    let w = world();
    unsafe {
        let a = attribute(o, w.s_ast)?;
        if type_of(a.0) != w.ast_type {
            return Err(Stop::No);
        }
        let owner = attribute(o, w.s_ctx)?;
        let (a, ctx) = (raw(a.0), context(owner.0)?);
        if a.is_null() { Err(Stop::No) } else { Ok(Seen { a, ctx, owner }) }
    }
}

#[inline]
pub unsafe fn set_attribute(o: O, name: O, v: O) -> Res<()> {
    if unsafe { PyObject_SetAttr(o, name, v) } == 0 { Ok(()) } else { Err(Stop::Raised) }
}

/// An object of ctypes for a pointer. As ctypes makes one for the result of a function: without the `__init__` of its class, which does something else
#[inline]
pub unsafe fn pointer(class: O, a: P) -> Res<Py> {
    let w = world();
    unsafe {
        let out = Py::own((w.new_pointer)(class, w.empty, std::ptr::null_mut()))?;
        **(out.0 as *const *mut P).add(2) = a;
        Ok(out)
    }
}

/// An object of this class for a term, as `AstRef.__init__` leaves it. `pointer`: what `ast` will be
pub unsafe fn wrap_as(class: O, pointer: O, a: P, ctx: P, owner: O) -> Res<Py> {
    let (w, z) = (world(), api());
    unsafe {
        (z.Z3_inc_ref)(ctx, a);
        let out = Py::own((w.new)(class, w.empty, std::ptr::null_mut())).and_then(|out| {
            set_attribute(out.0, w.s_ctx, owner)?; // first: `__del__` looks at it. From when `ast` is there on it gives back the reference
            set_attribute(out.0, w.s_ast, pointer)?;
            Ok(out)
        });
        if out.is_err() {
            (z.Z3_dec_ref)(ctx, a);
        }
        out
    }
}

/// `a` may be what libz3 has just made: it goes away with the next call unless somebody holds it
pub unsafe fn wrap(class: O, a: P, ctx: P, owner: O) -> Res<Py> {
    unsafe {
        let held = crate::z3::Term::new(ctx, a);
        wrap_as(class, pointer(world().ast_type, held.a)?.0, a, ctx, owner)
    }
}

/// The class that `_to_expr_ref` chooses for a bit vector
pub unsafe fn wrap_bv(a: P, ctx: P, owner: O) -> Res<Py> {
    let w = world();
    unsafe {
        let number = (api().Z3_get_ast_kind)(ctx, a) == known().numeral_ast;
        wrap(if number { w.number } else { w.bv }, a, ctx, owner)
    }
}

pub unsafe fn main_context() -> Res<(P, O)> {
    let w = world();
    unsafe {
        let owner = PyDict_GetItemWithError(w.globals, w.s_main);
        if owner.is_null() { Err(Stop::No) } else { Ok((context(owner)?, owner)) }
    }
}

// -- values -------------------------------------------------------------------------------------------------------------------

pub unsafe fn string(s: &[u8]) -> Res<Py> {
    unsafe { Py::own(PyUnicode_FromStringAndSize(s.as_ptr().cast(), s.len() as isize)) }
}

pub unsafe fn list(items: Vec<Py>) -> Res<Py> {
    unsafe {
        let out = Py::own(PyList_New(items.len() as isize))?;
        for (i, x) in items.into_iter().enumerate() {
            PyList_SetItem(out.0, i as isize, x.give());
        }
        Ok(out)
    }
}

pub unsafe fn tuple(items: Vec<Py>) -> Res<Py> {
    unsafe {
        let out = Py::own(PyTuple_New(items.len() as isize))?;
        for (i, x) in items.into_iter().enumerate() {
            PyTuple_SetItem(out.0, i as isize, x.give());
        }
        Ok(out)
    }
}

pub unsafe fn int(x: u64) -> Res<Py> {
    unsafe { Py::own(PyLong_FromUnsignedLongLong(x)) }
}

pub unsafe fn small(x: i64) -> Res<Py> {
    unsafe { Py::own(PyLong_FromLong(x)) }
}

pub fn truth(x: bool) -> Res<Py> {
    unsafe { Ok(Py::also(if x { &raw const _Py_TrueStruct } else { &raw const _Py_FalseStruct } as O)) }
}

pub unsafe fn text_of(o: O) -> Res<Vec<u8>> {
    unsafe {
        let mut n = 0;
        let s = PyUnicode_AsUTF8AndSize(o, &mut n);
        if s.is_null() { Err(Stop::Raised) } else { Ok(std::slice::from_raw_parts(s.cast(), n as usize).to_vec()) }
    }
}

/// The lowest limbs of a number, a negative one in two's complement. It has to fit in them.
pub unsafe fn cut(o: O, n: usize) -> Res<Vec<u64>> {
    unsafe {
        let mut out = vec![0u64; n];
        if _PyLong_AsByteArray(o, out.as_mut_ptr().cast(), 8 * n, 1, 1) == 0 { Ok(out) } else { Err(Stop::No) }
    }
}

pub unsafe fn is_list_or_tuple(o: O) -> bool {
    let c = unsafe { type_of(o) };
    c == &raw const PyList_Type as O || c == &raw const PyTuple_Type as O
}

pub unsafe fn big(x: &[u64]) -> Res<Py> {
    if x[1..].iter().all(|&v| v == 0) {
        return unsafe { int(x[0]) };
    }
    unsafe { Py::own(_PyLong_FromByteArray(x.as_ptr().cast(), 8 * x.len(), 1, 0)) }
}

#[inline]
pub unsafe fn is_int(o: O) -> bool {
    unsafe { type_of(o) == &raw const PyLong_Type as O }
}

/// A Python number as limbs, if it is a plain one and fits in so many bits. A truth value is one too.
pub unsafe fn number_of(o: O, bits: u32) -> Res<Vec<u64>> {
    unsafe {
        if !is_int(o) && type_of(o) != &raw const PyBool_Type as O {
            return Err(Stop::No);
        }
        let mut out = vec![0u64; limbs(bits)];
        if _PyLong_AsByteArray(o, out.as_mut_ptr().cast(), 8 * out.len(), 1, 0) != 0 {
            return Err(Stop::No); // negative, or too large
        }
        if bits % 64 != 0 && out[out.len() - 1] >> (bits % 64) != 0 {
            return Err(Stop::No);
        }
        Ok(out)
    }
}

unsafe fn long(o: O) -> Res<i64> {
    unsafe {
        let x = PyLong_AsLong(o);
        if x == -1 && !PyErr_Occurred().is_null() { Err(Stop::Raised) } else { Ok(x) }
    }
}

unsafe fn word(o: O) -> Res<u64> {
    unsafe {
        let x = PyLong_AsUnsignedLongLong(o);
        if x == !0 && !PyErr_Occurred().is_null() { Err(Stop::Raised) } else { Ok(x) }
    }
}

pub unsafe fn items(o: O) -> Res<Vec<Py>> {
    unsafe {
        let n = PySequence_Size(o);
        if n < 0 {
            return Err(Stop::Raised);
        }
        (0..n).map(|i| Py::own(PySequence_GetItem(o, i))).collect()
    }
}

unsafe fn longs(o: O) -> Res<Vec<i64>> {
    unsafe { items(o)?.iter().map(|x| long(x.0)).collect() }
}

// -- sessions -----------------------------------------------------------------------------------------------------------------

enum Kind {
    Printer(Printer),
    Symbols(Symbols, Vec<Option<Py>>),
    Evaluator { program: Program, outputs: Vec<Slot>, names: Vec<Py> },
    Fast { dag: Dag, program: Program, filled: usize },
}

/// Something that is kept between calls. What is in it goes before the context that it is in.
struct Session {
    kind: Kind,
    ctx: P,
    _owner: Py,
    busy: bool, // Python can come back here while it is asked for a value
}
const NAME: &CStr = c"evis_z3.session";

unsafe extern "C" fn free(o: O) {
    unsafe { drop(Box::from_raw(PyCapsule_GetPointer(o, NAME.as_ptr()) as *mut Session)) }
}

unsafe fn keep(kind: Kind, ctx: P, owner: Py) -> Res<Py> {
    unsafe {
        let p = Box::into_raw(Box::new(Session { kind, ctx, _owner: owner, busy: false }));
        let out = PyCapsule_New(p.cast(), NAME.as_ptr(), free);
        if out.is_null() {
            drop(Box::from_raw(p));
        }
        Py::own(out)
    }
}

struct Held(*mut Session);
impl Drop for Held {
    fn drop(&mut self) {
        unsafe { (*self.0).busy = false }
    }
}

unsafe fn hold(o: O) -> Res<Held> {
    unsafe {
        let p = PyCapsule_GetPointer(o, NAME.as_ptr()) as *mut Session;
        if p.is_null() {
            return Err(Stop::Raised);
        }
        if (*p).busy {
            return Err(Stop::No);
        }
        (*p).busy = true;
        Ok(Held(p))
    }
}

/// The term `o`, if it is of the context of the session
unsafe fn mine(s: &Session, o: O) -> Res<Seen> {
    let t = unsafe { seen(o) }?;
    if t.ctx == s.ctx { Ok(t) } else { Err(Stop::No) }
}

macro_rules! functions {
    ($($(#[$doc:meta])* $name:ident($args:ident: $n:literal) $body:block)*) => {
        $($(#[$doc])* unsafe extern "C" fn $name(_: O, args: *const O, n: isize) -> O {
            unsafe fn inner($args: &[O]) -> Res<Py> { unsafe { $body } }
            unsafe {
                if n != $n {
                    PyErr_SetString(PyExc_ValueError, concat!("evis_z3.", stringify!($name), " has ", stringify!($n), " arguments\0").as_ptr().cast());
                    return std::ptr::null_mut();
                }
                answer(inner(std::slice::from_raw_parts(args, n as usize)))
            }
        })*
        const TABLE: &[(&CStr, Fast)] = &[$((unsafe { CStr::from_bytes_with_nul_unchecked(concat!(stringify!($name), "\0").as_bytes()) }, $name)),*];
    };
}
type Fast = unsafe extern "C" fn(O, *const O, isize) -> O;

pub unsafe fn answer(r: Res<Py>) -> O {
    match r {
        Ok(x) => x.give(),
        Err(Stop::Raised) => std::ptr::null_mut(),
        Err(Stop::No) => {
            unsafe { PyErr_Clear() };
            none().give()
        }
    }
}

functions! {
    /// (address of Z3_mk_bvadd, numbers of the operators, more numbers, the classes [Ast, FuncDecl, Sort, ContextObj, Context, FuncDeclRef, BitVecRef, BitVecNumRef, BoolRef], globals of z3.z3, a term, its pointer)
    setup(x: 7) {
        let kinds: Vec<usize> = longs(x[1])?.iter().map(|&k| k as usize).collect();
        let more: Vec<c_int> = longs(x[2])?.iter().map(|&k| k as c_int).collect();
        if WORLD.get().is_none() {
            z3::setup(PyLong_AsVoidPtr(x[0]), &kinds, &more).map_err(|e| raised(&e))?;
            let classes: Vec<O> = items(x[3])?.into_iter().map(Py::give).collect(); // for as long as the process lives
            if classes.len() != 9 {
                return Err(raised("setup: 9 classes"));
            }
            let slot = |class: O| -> Res<unsafe extern "C" fn(O, O, O) -> O> {
                let new = PyType_GetSlot(class, 65); // Py_tp_new
                if new.is_null() { Err(raised("a class without __new__")) } else { Ok(std::mem::transmute::<P, unsafe extern "C" fn(O, O, O) -> O>(new)) }
            };
            if [1, 2].iter().any(|&i| PyType_GetSlot(classes[i], 65) != PyType_GetSlot(classes[0], 65)) || (5..9).any(|i| PyType_GetSlot(classes[i], 65) != PyType_GetSlot(classes[6], 65)) {
                return Err(raised("classes that are made in different ways"));
            }
            let name = |s: &CStr| Py::own(PyUnicode_InternFromString(s.as_ptr())).map(Py::give);
            let _ = WORLD.set(World {
                ast_type: classes[0], decl_type: classes[1], sort_type: classes[2], context_pointer: classes[3], context: classes[4], decl: classes[5], bv: classes[6], number: classes[7], truth: classes[8],
                new: slot(classes[6])?, new_pointer: slot(classes[0])?,
                empty: Py::own(PyTuple_New(0))?.give(), globals: Py::also(x[4]).give(),
                s_ast: name(c"ast")?, s_ctx: name(c"ctx")?, s_main: name(c"_main_ctx")?,
            });
        }
        let t = seen(x[5])?;
        if t.a != PyLong_AsVoidPtr(x[6]) {
            return Err(raised("the objects of ctypes are not laid out as they should be"));
        }
        let again = pointer(world().ast_type, t.a)?; // and one that is made here has the same in it
        if raw(again.0) != t.a {
            return Err(raised("the objects of ctypes are not laid out as they should be"));
        }
        tuple(vec![int((api().Z3_get_ast_id)(t.ctx, t.a) as u64)?, again])
    }

    /// (Context) -> what `Printer` keeps
    printer(x: 1) {
        let ctx = context(x[0])?;
        keep(Kind::Printer(Printer::new(ctx)), ctx, Py::also(x[0]))
    }

    /// (printer, term, declare) -> (lines, name)
    printer_lines(x: 3) {
        let held = hold(x[0])?;
        let s = &mut *held.0;
        let t = mine(s, x[1])?;
        let Kind::Printer(p) = &mut s.kind else { return Err(raised("not a printer")) };
        let mut text = vec![];
        let name = p.lines(t.a, PyObject_IsTrue(x[2]) == 1, &mut text)?;
        let mut lines = text.split(|&c| c == b'\n').map(|l| string(l)).collect::<Res<Vec<_>>>()?;
        lines.pop(); // there is one `\n` more than lines
        tuple(vec![list(lines)?, string(&name)?])
    }

    /// (printer, term) -> the text of the query
    printer_query(x: 2) {
        let held = hold(x[0])?;
        let s = &mut *held.0;
        let t = mine(s, x[1])?;
        let Kind::Printer(p) = &mut s.kind else { return Err(raised("not a printer")) };
        string(&p.query(t.a)?)
    }

    /// (term, bits in a group) -> [(start, text)], or the reason why it is not affine
    affine(x: 2) {
        let t = seen(x[0])?;
        match crate::dag::affine(t.ctx, t.a, long(x[1])? as usize)? {
            Affine::Refused(why) => string(why.as_bytes()),
            Affine::Texts(all) => list(all.iter().map(|(start, text)| tuple(vec![int(*start as u64)?, string(text)?])).collect::<Res<Vec<_>>>()?),
        }
    }

    /// (Context) -> what `Symbols` keeps
    symbols(x: 1) {
        let ctx = context(x[0])?;
        keep(Kind::Symbols(Symbols::new(ctx), vec![]), ctx, Py::also(x[0]))
    }

    /// (symbols, term) -> frozenset of names
    symbols_of(x: 2) {
        let held = hold(x[0])?;
        let s = &mut *held.0;
        let t = mine(s, x[1])?;
        let Kind::Symbols(all, made) = &mut s.kind else { return Err(raised("not symbols")) };
        let i = all.ask(t.a)? as usize;
        made.resize_with(all.sets.len(), || None);
        if made[i].is_none() {
            let names = all.sets[i].iter().map(|&n| string(&all.names[n as usize])).collect::<Res<Vec<_>>>()?;
            made[i] = Some(Py::own(PyFrozenSet_New(list(names)?.0))?);
        }
        Ok(Py::also(made[i].as_ref().unwrap().0))
    }

    /// ([terms]) -> what `Evaluator` keeps
    evaluator(x: 1) {
        let terms = items(x[0])?;
        let (ctx, owner) = match terms.first() {
            Some(t) => { let t = seen(t.0)?; (t.ctx, t.owner) }
            None => { let (ctx, owner) = main_context()?; (ctx, Py::also(owner)) }
        };
        let (mut dag, mut roots) = (Dag::new(ctx), vec![]);
        for t in &terms {
            let t = seen(t.0)?;
            if t.ctx != ctx {
                return Err(Stop::No);
            }
            roots.push(dag.learn(t.a)?);
        }
        let order = dag.order(&roots);
        let mut program = Program::new(1, false);
        program.add(&dag, &order)?;
        let outputs = roots.iter().map(|&r| program.of(r)).collect();
        let names = program.inputs.iter().map(|i| string(&i.name)).collect::<Res<Vec<_>>>()?;
        // the program has all numbers in it, and no term is looked at again
        keep(Kind::Evaluator { program, outputs, names }, ctx, owner)
    }

    /// (evaluator) -> [(name, bits)] of its symbols, [bits] of its results
    evaluator_shape(x: 1) {
        let held = hold(x[0])?;
        let s = &mut *held.0;
        let Kind::Evaluator { program, outputs, names, .. } = &mut s.kind else { return Err(raised("not an evaluator")) };
        let inputs = names.iter().zip(&program.inputs).map(|(n, i)| tuple(vec![Py::also(n.0), int(i.slot.bits as u64)?])).collect::<Res<Vec<_>>>()?;
        let results = outputs.iter().map(|o| int(o.bits as u64)).collect::<Res<Vec<_>>>()?;
        tuple(vec![list(inputs)?, list(results)?])
    }

    /// (evaluator, {name: value}) -> [value of each term]
    evaluator_run(x: 2) {
        let held = hold(x[0])?;
        let s = &mut *held.0;
        let Kind::Evaluator { program, outputs, names, .. } = &mut s.kind else { return Err(raised("not an evaluator")) };
        for (i, name) in names.iter().enumerate() {
            let slot = program.inputs[i].slot;
            let v = Py::own(PyObject_GetItem(x[1], name.0)).map_err(|_| Stop::No)?; // Python says it again, with its own words
            program.set(0, slot, &number_of(v.0, slot.bits)?);
        }
        program.run(0);
        list(outputs.iter().map(|&o| big(program.get(0, o))).collect::<Res<Vec<_>>>()?)
    }

    /// (Context, inputs) -> what `FastEvaluator` keeps
    fast(x: 2) {
        let ctx = context(x[0])?;
        keep(Kind::Fast { dag: Dag::new(ctx), program: Program::new(long(x[1])? as usize, true), filled: 0 }, ctx, Py::also(x[0]))
    }

    /// (fast, term, symbol(name, bits) -> [value for each input]) -> the first input in which the term is true, or -1
    fast_refuted(x: 3) {
        let held = hold(x[0])?;
        let s = &mut *held.0;
        let t = mine(s, x[1])?;
        let Kind::Fast { dag, program, filled } = &mut s.kind else { return Err(raised("not a fast evaluator")) };
        let root = dag.learn(t.a)?;
        if dag.nodes[root as usize].sort != crate::dag::Sort::Bool {
            return Err(Stop::No);
        }
        let order = dag.order(&[root]);
        program.add(dag, &order)?;
        while *filled < program.inputs.len() {
            let (slot, name) = (program.inputs[*filled].slot, string(&program.inputs[*filled].name)?);
            let bits = int(slot.bits as u64)?;
            let values = items(Py::own(PyObject_Vectorcall(x[2], [name.0, bits.0].as_ptr(), 2, std::ptr::null_mut()))?.0)?;
            if values.len() != program.rows.len() {
                return Err(raised("not a value for each input"));
            }
            for (row, v) in values.iter().enumerate() {
                program.set(row, slot, &number_of(v.0, slot.bits)?);
            }
            *filled += 1;
        }
        program.catch_up();
        let slot = program.of(root);
        match (0..program.rows.len()).find(|&r| program.get(r, slot)[0] != 0) {
            Some(r) => int(r as u64),
            None => small(-1),
        }
    }

    /// (evaluator of the addresses, where its symbols come from, evaluator of the results, where its symbols come from, [(bytes, alignment, is it a store?)], are there undefined results?,
    ///  (uses memory, step, offset, index or -1, scale, base or -1), (code, ctx, data), 624 words and the place of the generator, trials) -> (trials that agree, the generator after them)
    trials(x: 10) {
        let (a, b) = (hold(x[0])?, hold(x[2])?);
        let (Kind::Evaluator { program: addresses, outputs: ways, .. }, Kind::Evaluator { program: results, outputs, .. }) = (&mut (*a.0).kind, &mut (*b.0).kind) else { return Err(raised("not evaluators")) };
        let sources = |o: O, program: &Program, wide: &[u32]| -> Res<Vec<(Slot, Source)>> {
            let codes = longs(o)?;
            if codes.len() != program.inputs.len() {
                return Err(raised("not a source for each symbol"));
            }
            codes.iter().zip(&program.inputs).map(|(&c, i)| {
                let (from, bits) = match c {
                    -1 => (Source::Undefined, i.slot.bits),
                    0..16 => (Source::Gpr(c as usize), 64),
                    16..32 => (Source::Ymm(c as usize - 16), 256),
                    32..38 => (Source::Flag(c as usize - 32), 1),
                    _ => (Source::Load(c as usize - 64), *wide.get((c - 64) as usize).ok_or(Stop::No)?),
                };
                if bits == i.slot.bits && bits <= 256 { Ok((i.slot, from)) } else { Err(Stop::No) }
            }).collect()
        };
        let shape = items(x[4])?.iter().map(|p| longs(p.0)).collect::<Res<Vec<_>>>()?;
        let loads: Vec<u32> = shape.iter().filter(|p| p[2] == 0).map(|p| 8 * p[0] as u32).collect();
        let (address_inputs, result_inputs) = (sources(x[1], addresses, &[])?, sources(x[3], results, &loads)?);
        if outputs.len() != 38 + shape.len() - loads.len() || ways.len() != shape.len() || shape.iter().any(|p| p[0] < 1 || p[0] > 32 || p[1] < 1) || ways.iter().any(|w| w.bits != 64)
            || shape.iter().skip_while(|p| p[2] == 0).any(|p| p[2] == 0) || outputs.iter().take(38).zip([(64, 16), (256, 16), (1, 6)].iter().flat_map(|&(w, n)| std::iter::repeat_n(w, n))).any(|(o, w)| o.bits != w) {
            return Err(Stop::No);
        }
        let mut stores = outputs[38..].iter();
        let mut places = vec![];
        for (p, &way) in shape.iter().zip(ways.iter()) {
            let store = if p[2] == 0 { None } else { stores.next().copied() };
            if store.is_some_and(|s| s.bits as i64 != 8 * p[0]) {
                return Err(Stop::No);
            }
            places.push((way, Place { bytes: p[0] as u64, align: p[1] as u64, store }));
        }
        let (aim, stub) = (items(x[6])?, items(x[7])?);
        let state = items(x[8])?;
        if aim.len() != 6 || stub.len() != 3 || state.len() != 625 {
            return Err(raised("trials: not these shapes"));
        }
        let register = |o: O| -> Res<Option<usize>> { let r = long(o)?; if r < 16 { Ok((r >= 0).then_some(r as usize)) } else { Err(Stop::No) } };
        let (index, scale) = (register(aim[3].0)?, word(aim[4].0)?);
        let mut rng = Mersenne { state: [0; 624], at: long(state[624].0)? as usize };
        for (to, from) in rng.state.iter_mut().zip(&state) {
            *to = word(from.0)? as u32;
        }
        let outputs = outputs[..38].to_vec();
        let mut trial = Trial {
            addresses, places, address_inputs, results, outputs, result_inputs, undefined: PyObject_IsTrue(x[5]) == 1,
            aim: Aim { memory: PyObject_IsTrue(aim[0].0) == 1, step: word(aim[1].0)?, offset: word(aim[2].0)?, index: index.map(|i| (i, scale)), base: register(aim[5].0)? },
            stub: Stub { code: word(stub[0].0)? as usize, ctx: word(stub[1].0)? as *mut u8, data: word(stub[2].0)? as *mut u8 },
        };
        let done = trial.run(&mut rng, long(x[9])? as usize);
        let mut words = rng.state.iter().map(|&w| int(w as u64)).collect::<Res<Vec<_>>>()?;
        words.push(int(rng.at as u64)?);
        tuple(vec![int(done as u64)?, tuple(words)?])
    }

    /// (name, the function that it replaces, its class or None) -> what to put there: see terms.rs
    replacement(x: 3) {
        let class = if x[2] == &raw const _Py_NoneStruct as O { None } else { Some(x[2]) };
        crate::terms::replacement(x[0], x[1], class)
    }

    /// The names that `replacement` knows
    replacements(_x: 0) { crate::terms::names() }
}

// -- the module ---------------------------------------------------------------------------------------------------------------

#[repr(C)]
pub struct MethodDef {
    pub name: *const c_char,
    pub function: P,
    pub flags: c_int,
    pub doc: *const c_char,
}

#[repr(C)]
pub struct ModuleDef {
    head: [usize; 5], // ob_refcnt, ob_type, m_init, m_index, m_copy
    name: *const c_char,
    doc: *const c_char,
    size: isize,
    methods: *mut MethodDef,
    more: [usize; 4],
}
const FASTCALL: c_int = 0x80;

/// The digest of the sources, which build.sh gives to the compiler
const SOURCE: &str = concat!("", env!("EVIS_ACCEL_SOURCE"), "\0");

#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyInit_evis_z3() -> O {
    let mut methods: Vec<MethodDef> = TABLE.iter().map(|(name, f)| MethodDef { name: name.as_ptr(), function: *f as P, flags: FASTCALL, doc: std::ptr::null() }).collect();
    methods.push(MethodDef { name: std::ptr::null(), function: std::ptr::null_mut(), flags: 0, doc: std::ptr::null() });
    // the interpreter keeps both for as long as it lives
    let methods = Box::leak(methods.into_boxed_slice()).as_mut_ptr();
    let def = Box::leak(Box::new(ModuleDef { head: [1, 0, 0, 0, 0], name: c"evis_z3".as_ptr(), doc: std::ptr::null(), size: -1, methods, more: [0; 4] }));
    unsafe {
        let m = PyModule_Create2(def, 1013);
        if !m.is_null() && PyModule_AddStringConstant(m, c"source".as_ptr(), SOURCE.as_ptr().cast()) != 0 {
            Py_DecRef(m);
            return std::ptr::null_mut();
        }
        m
    }
}

//! A WebAssembly interpreter that runs three small programs.
use crate::{Sum, drive};
use wasmi::{Engine, Linker, Memory, Module, Store, TypedFunc};

pub struct Machine {
    store: Store<()>,
    memory: Memory,
    mandelbrot: TypedFunc<(i32, i32, i32), i32>,
    sort: TypedFunc<(i32, i32), i32>,
    crc: TypedFunc<i32, i32>,
}

fn machine() -> Machine {
    let wasm = wat::parse_str(include_str!("kernels.wat")).unwrap();
    let engine = Engine::default();
    let module = Module::new(&engine, &wasm[..]).unwrap();
    let mut store = Store::new(&engine, ());
    let it = Linker::new(&engine).instantiate_and_start(&mut store, &module).unwrap();
    Machine {
        memory: it.get_memory(&store, "memory").unwrap(),
        mandelbrot: it.get_typed_func(&store, "mandelbrot").unwrap(),
        sort: it.get_typed_func(&store, "sort").unwrap(),
        crc: it.get_typed_func(&store, "crc").unwrap(),
        store,
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn work_wasmi_kernels(m: &mut Machine) -> [i32; 3] {
    let inside = m.mandelbrot.call(&mut m.store, (56, 40, 60)).unwrap();
    let sorted = m.sort.call(&mut m.store, (4000, 12345)).unwrap();
    [inside, sorted, m.crc.call(&mut m.store, 24_000).unwrap()]
}

pub fn wasmi_kernels(name: &str) {
    drive(name, machine(), |m| m.memory.data_mut(&mut m.store).fill(0), work_wasmi_kernels, |m, out| {
        let mut sum = Sum::new();
        out.iter().for_each(|&x| sum.add(x as u32 as u64));
        sum.bytes(m.memory.data(&m.store));
        sum.end()
    });
}

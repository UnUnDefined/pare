//! Touching either guard page faults this test executable. Run with `cargo test --test guard`.
#![cfg(all(
    target_arch = "x86_64",
    target_os = "linux",
    target_env = "gnu",
    target_pointer_width = "64"
))]

use simd_bridge::{
    add_scaled, add_scaled_aligned, add_scaled_scalar, add_scaled_x2, add_scaled_x4, candidates,
};
use std::{ffi::c_void, io, ptr, slice};

const PROT_NONE: i32 = 0;
const PROT_READ: i32 = 1;
const PROT_WRITE: i32 = 2;
const MAP_PRIVATE: i32 = 2;
const MAP_ANONYMOUS: i32 = 0x20;

unsafe extern "C" {
    fn getpagesize() -> i32;
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut c_void;
    fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
}

struct Mapping {
    base: *mut c_void,
    page: usize,
}

impl Mapping {
    fn new() -> Self {
        // SAFETY: A fresh anonymous mapping with no requested address or file backing.
        let page = unsafe { getpagesize() } as usize;
        let base = unsafe {
            mmap(
                ptr::null_mut(),
                3 * page,
                PROT_NONE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert!(
            base.addr() != usize::MAX && !base.is_null(),
            "mmap: {}",
            io::Error::last_os_error()
        );
        let mapping = Self { base, page };
        mapping.protect_middle(PROT_READ | PROT_WRITE);
        mapping
    }

    fn middle(&self) -> *mut u32 {
        self.base.wrapping_byte_add(self.page).cast()
    }

    fn protect_middle(&self, prot: i32) {
        // SAFETY: The middle page is aligned and contained in this live mapping.
        let status = unsafe { mprotect(self.middle().cast(), self.page, prot) };
        assert_eq!(status, 0, "mprotect: {}", io::Error::last_os_error());
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: We own all three pages and no slices survive the test.
        unsafe { munmap(self.base, 3 * self.page) };
    }
}

#[test]
fn candidates_respect_both_slice_boundaries() {
    let src = Mapping::new();
    let dst = Mapping::new();
    let words = src.page / size_of::<u32>();
    // SAFETY: Both central pages are distinct, aligned, zero-filled, and writable.
    // The mutable reference into src ends before it becomes read-only.
    unsafe { slice::from_raw_parts_mut(src.middle(), words) }.fill(0x8000_0003);
    src.protect_middle(PROT_READ);
    // SAFETY: These slices span the accessible central pages only. Neither mapping
    // changes permissions again, and both live until all uses of the slices end.
    let input = unsafe { slice::from_raw_parts(src.middle(), words) };
    let output = unsafe { slice::from_raw_parts_mut(dst.middle(), words) };

    // Exercise all vector tails both with short buffers and after long blocks.
    for op in [
        add_scaled,
        add_scaled_aligned,
        add_scaled_scalar,
        add_scaled_x2,
        add_scaled_x4,
        candidates::short,
        candidates::blocked,
        candidates::aligned,
        candidates::masked,
    ] {
        for len in (0..=64).chain(256..=271) {
            // Place each slice against either guard independently to vary relative alignment.
            for start_in in [0, words - len] {
                for start_out in [0, words - len] {
                    output.fill(17);
                    let range = start_out..start_out + len;
                    op(
                        &mut output[range.clone()],
                        &input[start_in..start_in + len],
                        2,
                    );
                    // 17 + 2 * 0x8000_0003 wraps to 23. Check the writable side as well.
                    assert!(output[..range.start].iter().all(|&x| x == 17));
                    assert!(output[range.clone()].iter().all(|&x| x == 23));
                    assert!(output[range.end..].iter().all(|&x| x == 17));
                }
            }
        }
    }
}

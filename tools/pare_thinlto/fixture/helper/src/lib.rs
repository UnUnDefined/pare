//! Functions of another crate, none of them generic and none marked `#[inline]`. Without LTO every call of them is a call of
//! something unknown. Their sizes are chosen around the limits of ThinLTO: it copies functions of up to 100 LLVM instructions into
//! the calling crate, and what LLVM then inlines has a limit of its own.

macro_rules! stir {
    ($h:ident, $x:expr; $($k:literal)*) => { $( $h = ($h ^ ($x as u32).wrapping_add($k)).wrapping_mul(0x9E37_79B1).rotate_left($k % 31 + 1); )* };
}

/// Many statements in Rust, one instruction for LLVM. rustc itself makes short functions `#[inline]`, and it counts statements. This
/// keeps it from doing so, else there would be nothing left to see here.
macro_rules! many_statements {
    ($h:ident; $($k:literal)*) => { $( $h = $h.wrapping_add($k); )* };
}

/// Few instructions: copied and inlined.
pub fn small(data: &[u8]) -> u32 {
    let mut h = 0u32;
    for &b in data {
        h = h.wrapping_mul(31).wrapping_add(b as u32);
    }
    many_statements!(h; 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89 90 91 92 93 94 95 96 97 98 99 100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115 116 117 118 119 120);
    h
}

/// About 90 instructions: copied, but too long to be inlined at each of several calls.
pub fn copied_only(h: u32, x: u8) -> u32 {
    let mut h = h;
    many_statements!(h; 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89 90 91 92 93 94 95 96 97 98 99 100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115 116 117 118 119 120);
    stir!(h, x; 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21);
    h
}

/// About 200 instructions: copied only if the limit is raised to 300.
pub fn medium(h: u32, x: u8) -> u32 {
    let mut h = h;
    stir!(h, x; 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50);
    h
}

/// Never copied.
pub fn large(h: u32, x: u8) -> u32 {
    let mut h = h;
    stir!(h, x; 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50
              51 52 53 54 55 56 57 58 59 60 61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89 90 91 92 93 94 95 96 97 98 99 100);
    h
}

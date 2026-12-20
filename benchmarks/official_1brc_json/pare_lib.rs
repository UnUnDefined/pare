// Keep the compiler output byte-for-byte intact. Its link_section spelling
// needs a pre-2024 edition. The benchmark crate and kernels.rs use 2024.
#[path = ".build/find_non_ascii.rs"]
mod ascii;
#[path = ".build/count_byte.rs"]
mod count;
#[path = ".build/find_delim4.rs"]
mod delim;

pub use ascii::find_non_ascii;
pub use count::count_byte;
pub use delim::find_delim4;

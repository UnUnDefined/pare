//! Reads region contracts, runs them on made-up inputs, and writes down what cannot be true and what might be.
pub mod contract;
pub mod eval;
mod gf2;
pub mod inputs;
mod isa;
pub mod json;
mod laws;
pub mod probe;
pub mod wide;

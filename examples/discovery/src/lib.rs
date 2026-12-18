//! A standalone library for testing SIMD Bridge's loop scanner.

/// The built-in contract, with index syntax and renamed arguments.
#[inline(never)]
pub fn accumulate(weight: u32, output: &mut [u32], input: &[u32]) {
    assert_eq!(output.len(), input.len());
    for i in 0..output.len() {
        output[i] = output[i].wrapping_add(input[i].wrapping_mul(weight));
    }
}

/// Different overflow behavior. This must stay outside the add_scaled matcher.
#[inline(never)]
pub fn saturating(weight: u32, output: &mut [u32], input: &[u32]) {
    assert_eq!(output.len(), input.len());
    for i in 0..output.len() {
        output[i] = output[i].saturating_add(input[i].wrapping_mul(weight));
    }
}

#[inline(never)]
pub fn checksum(words: &[u32]) -> u32 {
    let mut total = 0u32;
    let mut i = 0;
    while i < words.len() {
        total = total.wrapping_add(words[i]);
        i += 1;
    }
    total
}

#[inline(never)]
pub fn lookup(keys: &[u32], table: &[u32], output: &mut [u32]) {
    for (&key, d) in keys.iter().zip(output.iter_mut()) {
        *d = table[key as usize];
    }
}

#[inline(never)]
pub fn positive_sum(values: &[f32]) -> f32 {
    values.iter().copied().filter(|x| *x > 0.0).sum()
}

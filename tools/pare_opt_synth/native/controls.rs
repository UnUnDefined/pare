//! Loops whose class is known, to see whether the census finds what is there. The name says what it has to answer.
const HEX: [u8; 256] = { let mut t = [255u8; 256]; let mut i = 0; while i < 10 { t[48 + i] = i as u8; i += 1 } i = 0; while i < 6 { t[65 + i] = 10 + i as u8; t[97 + i] = 10 + i as u8; i += 1 } t };
const B32: [u8; 256] = { let mut t = [255u8; 256]; let mut i = 0; while i < 26 { t[65 + i] = i as u8; i += 1 } i = 0; while i < 6 { t[50 + i] = 26 + i as u8; i += 1 } t };

#[no_mangle] pub fn map_lower(src: &[u8], dst: &mut [u8]) { for (d, s) in dst.iter_mut().zip(src) { *d = s.to_ascii_lowercase() } }
#[no_mangle] pub fn map_upper_in_place(buf: &mut [u8]) { for b in buf { *b = b.to_ascii_uppercase() } }
#[no_mangle] pub fn map_table(src: &[u8], dst: &mut [u8]) { for (d, s) in dst.iter_mut().zip(src) { *d = HEX[*s as usize] } }
#[no_mangle] pub fn map_reverse_bits(src: &[u8], dst: &mut [u8]) { for (d, s) in dst.iter_mut().zip(src) { *d = s.reverse_bits() } }
#[no_mangle] pub fn map_fix_in_place(buf: &mut [u8]) { for c in buf { if !matches!(c, b'A' | b'a' | b'C' | b'c' | b'G' | b'g' | b'T' | b't' | b'N' | b'n') { *c = b'N' } } }
#[no_mangle] pub fn checked_hex(src: &[u8], dst: &mut [u8]) -> Option<usize> { let n = src.len().min(dst.len()); for i in 0..n { let v = HEX[src[i] as usize]; if v == 255 { return Some(i) } dst[i] = v } None }
#[no_mangle] pub fn checked_base32(src: &[u8], dst: &mut [u8]) -> Result<(), u8> { for (d, s) in dst.iter_mut().zip(src) { let v = B32[*s as usize]; if v == 255 { return Err(*s) } *d = v } Ok(()) }
#[no_mangle] pub fn checked_digit(src: &[u8], dst: &mut [u8]) -> bool { for (d, s) in dst.iter_mut().zip(src) { let v = s.wrapping_sub(48); if v > 9 { return false } *d = v } true }
#[no_mangle] pub fn checked_panic(src: &[u8], dst: &mut [u8]) { for (d, s) in dst.iter_mut().zip(src) { assert!(s.is_ascii()); *d = s ^ 32 } }

#[no_mangle] pub fn no_regroup_hex(src: &[u8], dst: &mut [u8]) { for (d, s) in dst.iter_mut().zip(src.chunks_exact(2)) { *d = HEX[s[0] as usize] << 4 | HEX[s[1] as usize] & 15 } }
#[no_mangle] pub fn no_table_at_run_time(src: &[u8], dst: &mut [u8], t: &[u8; 256]) { for (d, s) in dst.iter_mut().zip(src) { *d = t[*s as usize] } }
#[no_mangle] pub fn no_key_of_the_loop(src: &[u8], dst: &mut [u8], key: u8) { for (d, s) in dst.iter_mut().zip(src) { *d = s ^ key } }
#[no_mangle] pub fn no_prefix_xor(src: &[u8], dst: &mut [u8]) { let mut a = 0; for (d, s) in dst.iter_mut().zip(src) { a ^= s; *d = a } }
#[no_mangle] pub fn no_compress(src: &[u8], dst: &mut [u8]) -> usize { let mut n = 0; for s in src { if *s != b' ' { dst[n] = *s; n += 1 } } n }

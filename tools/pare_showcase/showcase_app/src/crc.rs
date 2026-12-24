//! Three checksums the way every textbook has them: one table, one byte per turn. Written for this showcase, because the CRC crates
//! that people use bring their own SIMD.

const fn table32(poly: u32) -> [u32; 256] {
    let mut t = [0; 256];
    let mut i = 0;
    while i < 256 {
        let (mut c, mut bit) = (i as u32, 0);
        while bit < 8 {
            c = if c & 1 == 1 { poly ^ (c >> 1) } else { c >> 1 };
            bit += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
}

const fn table64(poly: u64) -> [u64; 256] {
    let mut t = [0; 256];
    let mut i = 0;
    while i < 256 {
        let (mut c, mut bit) = (i as u64, 0);
        while bit < 8 {
            c = if c & 1 == 1 { poly ^ (c >> 1) } else { c >> 1 };
            bit += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
}

static IEEE: [u32; 256] = table32(0xedb8_8320);
static CASTAGNOLI: [u32; 256] = table32(0x82f6_3b78);
static XZ: [u64; 256] = table64(0xc96c_5795_d787_0f42);

/// CRC-32 of zip, gzip and PNG.
pub fn crc32(data: &[u8]) -> u32 {
    let mut c = !0;
    for &b in data {
        c = IEEE[((c ^ b as u32) & 0xff) as usize] ^ (c >> 8);
    }
    !c
}

/// CRC-32C of iSCSI, ext4 and Snappy.
pub fn crc32c(data: &[u8]) -> u32 {
    let mut c = !0;
    for &b in data {
        c = CASTAGNOLI[((c ^ b as u32) & 0xff) as usize] ^ (c >> 8);
    }
    !c
}

/// CRC-64 of xz.
pub fn crc64(data: &[u8]) -> u64 {
    let mut c = !0;
    for &b in data {
        c = XZ[((c ^ b as u64) & 0xff) as usize] ^ (c >> 8);
    }
    !c
}

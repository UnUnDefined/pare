//! Unsigned integers of up to 256 bits, for the node widths that do not fit a machine word.
use std::cmp::Ordering;

/// Least significant limb first.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug, Hash)]
pub struct U256(pub [u64; 4]);

impl From<u64> for U256 {
    fn from(v: u64) -> Self {
        U256([v, 0, 0, 0])
    }
}

impl From<u128> for U256 {
    fn from(v: u128) -> Self {
        U256([v as u64, (v >> 64) as u64, 0, 0])
    }
}

impl Ord for U256 {
    fn cmp(&self, o: &Self) -> Ordering {
        self.0.iter().rev().cmp(o.0.iter().rev())
    }
}

impl PartialOrd for U256 {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

impl U256 {
    pub const ZERO: U256 = U256([0; 4]);
    pub const ONE: U256 = U256([1, 0, 0, 0]);

    pub fn low128(self) -> u128 {
        self.0[0] as u128 | (self.0[1] as u128) << 64
    }

    /// The largest value of `w` bits.
    pub fn mask(w: u32) -> U256 {
        let mut r = [0; 4];
        for (i, x) in r.iter_mut().enumerate() {
            let below = 64 * i as u32;
            *x = if w >= below + 64 {
                !0
            } else if w > below {
                !0 >> (64 - (w - below))
            } else {
                0
            };
        }
        U256(r)
    }

    pub fn bit(k: u32) -> U256 {
        let mut r = [0; 4];
        r[k as usize / 64] = 1 << (k % 64);
        U256(r)
    }

    pub fn test(self, k: u32) -> bool {
        self.0[k as usize / 64] >> (k % 64) & 1 == 1
    }

    pub fn is_zero(self) -> bool {
        self == U256::ZERO
    }

    fn zip(self, o: U256, f: impl Fn(u64, u64) -> u64) -> U256 {
        U256(std::array::from_fn(|i| f(self.0[i], o.0[i])))
    }

    pub fn and(self, o: U256) -> U256 {
        self.zip(o, |a, b| a & b)
    }

    pub fn or(self, o: U256) -> U256 {
        self.zip(o, |a, b| a | b)
    }

    pub fn xor(self, o: U256) -> U256 {
        self.zip(o, |a, b| a ^ b)
    }

    /// The sum and the carry out of bit 255.
    pub fn carrying(self, o: U256) -> (U256, bool) {
        let (mut r, mut carry) = ([0; 4], false);
        for (i, x) in r.iter_mut().enumerate() {
            let (s, c) = self.0[i].overflowing_add(o.0[i]);
            let (s, d) = s.overflowing_add(carry as u64);
            (*x, carry) = (s, c || d);
        }
        (U256(r), carry)
    }

    pub fn add(self, o: U256) -> U256 {
        self.carrying(o).0
    }

    pub fn neg(self) -> U256 {
        self.xor(U256([!0; 4])).add(U256::ONE)
    }

    pub fn sub(self, o: U256) -> U256 {
        self.add(o.neg())
    }

    /// The whole product, 512 bits.
    fn product(self, o: U256) -> [u64; 8] {
        let mut r = [0u64; 8];
        for i in 0..4 {
            let mut carry = 0u128;
            for j in 0..4 {
                let t = self.0[i] as u128 * o.0[j] as u128 + r[i + j] as u128 + carry;
                r[i + j] = t as u64;
                carry = t >> 64;
            }
            r[i + 4] = carry as u64;
        }
        r
    }

    pub fn mul(self, o: U256) -> U256 {
        let r = self.product(o);
        U256([r[0], r[1], r[2], r[3]])
    }

    /// Is the product more than `most`?
    pub fn product_exceeds(self, o: U256, most: U256) -> bool {
        let r = self.product(o);
        r[4..] != [0; 4] || U256([r[0], r[1], r[2], r[3]]) > most
    }

    pub fn shl(self, k: u32) -> U256 {
        let (limbs, bits) = (k as usize / 64, k % 64);
        let at = |i: usize, back: usize| if i >= back { self.0[i - back] } else { 0 };
        // Shifting twice, because 64 - bits can be 64.
        U256(std::array::from_fn(|i| {
            at(i, limbs) << bits | at(i, limbs + 1) >> 1 >> (63 - bits)
        }))
    }

    pub fn shr(self, k: u32) -> U256 {
        let (limbs, bits) = (k as usize / 64, k % 64);
        let at = |i: usize| self.0.get(i).copied().unwrap_or(0);
        U256(std::array::from_fn(|i| {
            at(i + limbs) >> bits | at(i + limbs + 1) << 1 << (63 - bits)
        }))
    }

    pub fn bits(self) -> u32 {
        let top = (0..4).rev().find(|&i| self.0[i] != 0);
        top.map_or(0, |i| 64 * i as u32 + 64 - self.0[i].leading_zeros())
    }

    pub fn ones(self) -> u32 {
        self.0.iter().map(|x| x.count_ones()).sum()
    }

    pub fn trailing_zeros(self) -> Option<u32> {
        let low = (0..4).find(|&i| self.0[i] != 0);
        low.map(|i| 64 * i as u32 + self.0[i].trailing_zeros())
    }

    /// Quotient and remainder. The divisor is not zero.
    pub fn divide(self, by: U256) -> (U256, U256) {
        let (mut q, mut r) = (U256::ZERO, U256::ZERO);
        for k in (0..self.bits()).rev() {
            let high = r.test(255);
            r = r.shl(1);
            r.0[0] |= self.test(k) as u64;
            if high || r >= by {
                r = r.sub(by);
                q = q.or(U256::bit(k));
            }
        }
        (q, r)
    }

    /// A decimal magnitude that fits in 256 bits, negated modulo 2^256 if signed.
    pub fn parse(s: &[u8]) -> Option<U256> {
        let (minus, digits) = match s {
            [b'-', rest @ ..] => (true, rest),
            _ => (false, s),
        };
        if digits.is_empty() {
            return None;
        }
        let mut r = U256::ZERO;
        for part in digits.chunks(18) {
            let mut v = 0u64;
            for &d in part {
                if !d.is_ascii_digit() {
                    return None;
                }
                v = v * 10 + (d - b'0') as u64;
            }
            let scale = 10u128.pow(part.len() as u32);
            let mut carry = v as u128;
            for limb in &mut r.0 {
                let product = *limb as u128 * scale + carry;
                *limb = product as u64;
                carry = product >> 64;
            }
            if carry != 0 {
                return None;
            }
        }
        Some(if minus { r.neg() } else { r })
    }
}

impl std::fmt::LowerHex for U256 {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match (0..4).rev().find(|&i| self.0[i] != 0) {
            None => write!(f, "0"),
            Some(top) => {
                write!(f, "{:x}", self.0[top])?;
                (0..top)
                    .rev()
                    .try_for_each(|i| write!(f, "{:016x}", self.0[i]))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agrees_with_u128() {
        let some = [
            0u128,
            1,
            2,
            7,
            0xffff_ffff_ffff_ffff,
            1 << 64,
            (1 << 127) - 3,
            1 << 100,
            !0,
        ];
        for a in some {
            for b in some {
                let (x, y) = (U256::from(a), U256::from(b));
                assert_eq!(x.add(y).low128(), a.wrapping_add(b));
                assert_eq!(x.sub(y).low128(), a.wrapping_sub(b));
                assert_eq!(x.mul(y).low128(), a.wrapping_mul(b));
                assert_eq!(x.cmp(&y), a.cmp(&b));
                if let (Some(q), Some(r)) = (a.checked_div(b), a.checked_rem(b)) {
                    assert_eq!(x.divide(y), (U256::from(q), U256::from(r)));
                }
            }
            for k in 0..128 {
                assert_eq!(U256::from(a).shr(k).low128(), a >> k);
                assert_eq!(U256::from(a).shl(k).low128(), a << k);
            }
            assert_eq!(U256::from(a).bits(), 128 - a.leading_zeros());
            assert_eq!(U256::from(a).ones(), a.count_ones());
        }
    }

    #[test]
    fn beyond_128_bits() {
        let top = U256::mask(256);
        assert_eq!(top.add(U256::ONE), U256::ZERO);
        assert!(top.carrying(U256::ONE).1);
        assert_eq!(top.mul(top), U256::ONE); // (-1) * (-1)
        assert!(top.product_exceeds(U256::from(2u64), top));
        assert!(!top.product_exceeds(U256::ONE, top));
        assert_eq!(top.divide(top), (U256::ONE, U256::ZERO));
        assert_eq!(top.divide(U256::from(3u64)).0.mul(U256::from(3u64)), top);
        for k in 0..256 {
            assert_eq!(U256::ONE.shl(k), U256::bit(k));
            assert_eq!(U256::bit(k).shr(k), U256::ONE);
            assert_eq!(U256::bit(k).trailing_zeros(), Some(k));
            assert_eq!(U256::mask(k + 1).bits(), k + 1);
        }
        assert_eq!(U256::ONE.shl(256), U256::ZERO);
    }

    #[test]
    fn decimal() {
        let s = b"115792089237316195423570985008687907853269984665640564039457584007913129639935";
        assert_eq!(U256::parse(s), Some(U256::mask(256)));
        assert_eq!(
            U256::parse(
                b"115792089237316195423570985008687907853269984665640564039457584007913129639936"
            ),
            None
        );
        assert_eq!(U256::parse(b"-1"), Some(U256::mask(256)));
        assert_eq!(
            U256::parse(b"340282366920938463463374607431768211456"),
            Some(U256::bit(128))
        );
        assert_eq!(format!("{:x}", U256::bit(68)), "100000000000000000");
        for bad in [&b""[..], b"-", b"12a", b"+3"] {
            assert_eq!(U256::parse(bad), None);
        }
    }
}

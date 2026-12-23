//! Linear algebra over GF(2), and tables of 256 entries as two lookups of 16.

/// The xor of the columns chosen by the bits of x.
pub fn apply(cols: &[u128], x: u128) -> u128 {
    cols.iter()
        .enumerate()
        .filter(|(j, _)| x >> j & 1 == 1)
        .fold(0, |r, (_, c)| r ^ c)
}

/// The rows of an 8 by 8 matrix given by its columns: bit j of row i is bit i of column j.
pub fn transpose8(cols: &[u8]) -> [u8; 8] {
    std::array::from_fn(|i| {
        cols.iter()
            .enumerate()
            .fold(0, |r, (j, c)| r | (c >> i & 1) << j)
    })
}

pub type Halves = ([u8; 16], [u8; 16]);

/// Two lookups that share a bit exactly on the bytes with a nonzero entry. There is such a pair if the table has
/// at most 8 different rows of 16.
pub fn class_pair(table: &[u128]) -> Option<Halves> {
    // The first entry of a row is its highest bit, so that rows sort like Python's tuples.
    let row = |hi: usize| (0..16).fold(0u16, |r, lo| r << 1 | (table[hi * 16 + lo] != 0) as u16);
    let rows: [u16; 16] = std::array::from_fn(row);
    let mut kinds: Vec<u16> = rows.iter().copied().filter(|&r| r != 0).collect();
    kinds.sort_unstable();
    kinds.dedup();
    if kinds.is_empty() || kinds.len() > 8 {
        return None;
    }
    let low = |lo: usize| {
        kinds
            .iter()
            .enumerate()
            .fold(0, |r, (k, row)| r | ((row >> (15 - lo) & 1) as u8) << k)
    };
    let high = |hi: usize| {
        kinds
            .iter()
            .position(|&k| k == rows[hi])
            .map_or(0, |k| 1 << k)
    };
    Some((std::array::from_fn(low), std::array::from_fn(high)))
}

/// f(x) = low[x & 15] & high[x >> 4], if there is such a pair for a table of bytes.
pub fn map_pair(table: &[u128]) -> Option<Halves> {
    let (mut low, mut high) = ([0u8; 16], [0u8; 16]);
    for (x, &v) in table.iter().enumerate() {
        low[x & 15] |= v as u8;
        high[x >> 4] |= v as u8;
    }
    table
        .iter()
        .enumerate()
        .all(|(x, &v)| (low[x & 15] & high[x >> 4]) as u128 == v)
        .then_some((low, high))
}

/// Up to 512 bits: several carried values side by side.
pub type Word = [u64; 8];

pub fn xor(a: Word, b: Word) -> Word {
    std::array::from_fn(|i| a[i] ^ b[i])
}

/// A matrix found column by column from the answers to single bits, on several inputs that have to agree.
pub struct Solver {
    columns: Vec<Option<(Word, bool)>>, // and whether the answer counts
}

impl Solver {
    pub fn new(bits: usize) -> Solver {
        Solver {
            columns: vec![None; bits],
        }
    }

    /// f(bit j) ^ f(0), and whether that input meets all conditions. False: it contradicts an earlier answer.
    pub fn column(&mut self, j: usize, v: Word, valid: bool) -> bool {
        match self.columns[j] {
            Some((old, true)) => old == v || !valid,
            Some((_, false)) if !valid => true,
            _ => {
                self.columns[j] = Some((v, valid));
                true
            }
        }
    }

    pub fn apply(&self, x: &Word) -> Word {
        let chosen = |j: usize| x[j / 64] >> (j % 64) & 1 == 1;
        self.columns
            .iter()
            .enumerate()
            .filter(|(j, _)| chosen(*j))
            .fold([0; 8], |r, (_, c)| xor(r, c.map_or([0; 8], |c| c.0)))
    }

    /// Every column comes from inputs that count.
    pub fn settled(&self) -> bool {
        self.columns.iter().all(|c| c.is_some_and(|c| c.1))
    }

    pub fn trivial(&self) -> bool {
        self.columns.iter().flatten().all(|c| c.0 == [0; 8])
    }

    pub fn hex(&self) -> String {
        let one = |c: &Option<(Word, bool)>| {
            let digits: String = c
                .map_or([0; 8], |c| c.0)
                .iter()
                .rev()
                .map(|x| format!("{x:016x}"))
                .collect();
            format!("\"{:0>1}\"", digits.trim_start_matches('0'))
        };
        self.columns.iter().map(one).collect::<Vec<_>>().join(",")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_classes() {
        let set = |f: &dyn Fn(u8) -> bool| (0..=255).map(|x| f(x) as u128).collect::<Vec<_>>();
        let holds = |table: &[u128], (low, high): Halves| {
            (0..256).all(|x| (low[x & 15] & high[x >> 4] != 0) == (table[x] != 0))
        };
        for f in [
            &|c: u8| c.is_ascii_alphanumeric() as u8 == 1,
            &|c: u8| b"\"\\\n".contains(&c),
            &|c: u8| !(0x20..=0x7e).contains(&c),
        ] as [&dyn Fn(u8) -> bool; 3]
        {
            let table = set(f);
            assert!(holds(&table, class_pair(&table).unwrap()));
        }
        // Nine different rows do not fit eight bits.
        assert!(class_pair(&set(&|c| c >> 4 < 9 && c & 15 == c >> 4)).is_none());
        assert!(class_pair(&set(&|c| c >> 4 < 8 && c & 15 == c >> 4)).is_some());
        assert!(class_pair(&set(&|_| false)).is_none());
    }

    #[test]
    fn byte_maps() {
        let (low, high): Halves = (
            std::array::from_fn(|i| (i * 37) as u8),
            std::array::from_fn(|i| !(i as u8 * 11)),
        );
        let table: Vec<u128> = (0..256)
            .map(|x| (low[x & 15] & high[x >> 4]) as u128)
            .collect();
        let (a, b) = map_pair(&table).unwrap();
        assert!((0..256).all(|x| (a[x & 15] & b[x >> 4]) as u128 == table[x]));
        assert!(map_pair(&(0..256).map(|x| (x * 7) & 255).collect::<Vec<_>>()).is_none());
    }

    #[test]
    fn matrices() {
        let cols: Vec<u8> = (0..8).map(|j| (0x1du32 << j) as u8).collect();
        let rows = transpose8(&cols);
        let wide: Vec<u128> = cols.iter().map(|&c| c as u128).collect();
        for x in 0..256u128 {
            let by_rows = (0..8).fold(0, |r, i| {
                r | ((rows[i] as u128 & x).count_ones() as u128 & 1) << i
            });
            assert_eq!(apply(&wide, x), by_rows);
        }
        assert_eq!(transpose8(&transpose8(&cols)).to_vec(), cols);
    }

    #[test]
    fn solving_a_crc() {
        // One byte step of the reflected CRC-32: s >> 8 ^ T[s & 255].
        let step = |mut s: u64| {
            (0..8).for_each(|_| s = s >> 1 ^ if s & 1 == 1 { 0xedb8_8320 } else { 0 });
            s
        };
        let word = |v: u64| -> Word { std::array::from_fn(|i| if i == 0 { v } else { 0 }) };
        let mut m = Solver::new(32);
        assert!((0..32).all(|j| m.column(j, word(step(1 << j)), true)));
        for x in [0u64, 1, 0xdead_beef, 0xffff_ffff] {
            assert_eq!(m.apply(&word(x)), word(step(x)));
        }
        assert!(!m.column(3, word(5), true)); // another input says otherwise
        assert!(m.column(3, word(5), false)); // one that does not count
        assert!(!m.trivial() && m.hex().starts_with("\"77073096\""));
    }
}

//! Radix sort of records by three keys.
use crate::{Rng, Sum, drive};

#[derive(Clone, Copy)]
pub struct Trade {
    at: u64,
    price: f64,
    account: u32,
}

pub struct Trades {
    given: Vec<Trade>,
    now: Vec<Trade>,
}

/// Trades of a day: times with bursts, prices that walk around, and few accounts that do most of it
fn trades() -> Trades {
    let mut r = Rng::new(0x0a11_ce07);
    let mut price = 120.0;
    let given: Vec<Trade> = (0..100_000)
        .map(|_| {
            price += r.normal() * 0.02;
            let second = if r.below(3) == 0 { 34_200 + r.skewed(1800) } else { 34_200 + r.below(23_400) };
            Trade { at: 1_700_000_000_000_000 + second as u64 * 1_000_000 + r.below(40) as u64 * 25_000, price: ((price + r.normal()) * 100.0).round() / 100.0 - 118.0, account: r.skewed(50_000) as u32 }
        })
        .collect();
    Trades { now: given.clone(), given }
}

/// By time, then by price, then by account: the last key is sorted first.
#[unsafe(no_mangle)]
#[inline(never)]
pub fn work_radsort_records(s: &mut Trades) {
    radsort::sort_by_key(&mut s.now, |t| t.account);
    radsort::sort_by_key(&mut s.now, |t| t.price);
    radsort::sort_by_key(&mut s.now, |t| t.at);
}

pub fn radsort_records(name: &str) {
    drive(name, trades(), |s| s.now.copy_from_slice(&s.given), work_radsort_records, |s, _| {
        assert!(s.now.is_sorted_by(|a, b| (a.at, a.price, a.account) <= (b.at, b.price, b.account)));
        let mut sum = Sum::new();
        for t in &s.now {
            sum.add(t.at);
            sum.f64(t.price);
            sum.add(t.account as u64);
        }
        sum.end()
    });
}

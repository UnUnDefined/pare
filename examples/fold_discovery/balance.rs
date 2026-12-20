/// Nonnegative charges cannot lower the balance below the reserve.
pub fn remaining(charges: &[u32], start: u32, floor: u32) -> u32 {
    let mut balance = start;
    for &charge in charges {
        balance = balance.saturating_sub(charge).max(floor);
    }
    balance
}

/// Negative control. An underflow here can make the balance increase again.
pub fn rolling(charges: &[u32], start: u32, floor: u32) -> u32 {
    let mut balance = start;
    for &charge in charges {
        balance = balance.wrapping_sub(charge).max(floor);
    }
    balance
}

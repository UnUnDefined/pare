pub fn max_excursion(samples: &[u32], seed: u32, baseline: u32) -> u32 {
    let mut peak = seed;
    for &value in samples {
        peak = peak.max(value.saturating_sub(baseline));
    }
    peak
}

pub fn retained_flags(masks: &[u32], initial: u32, required: u32) -> u32 {
    let mut active = initial;
    for &mask in masks {
        active = (active & mask) | required;
    }
    active
}

pub fn watched_toggles(events: &[u32], initial: u32, watched: u32) -> u32 {
    let mut parity = initial;
    for &event in events {
        parity = parity ^ (event & watched);
    }
    parity
}

pub fn rewind_words(widths: &[u32], initial_byte: u32) -> u32 {
    let mut cursor = initial_byte;
    for &width in widths {
        cursor = cursor.wrapping_sub(width.wrapping_mul(4));
    }
    cursor
}

pub fn inventory(requests: &[u32], stock: u32) -> u32 {
    let mut left = stock;
    for &units in requests {
        left = left.saturating_sub(units);
    }
    left
}

pub fn rationed_inventory(requests: &[u32], stock: u32, limit: u32) -> u32 {
    let mut left = stock;
    for &units in requests {
        left = left.saturating_sub(units.min(limit));
    }
    left
}

pub fn framed_length(lengths: &[u32], header_size: u32) -> u32 {
    let mut bytes = header_size;
    for &payload in lengths {
        bytes = bytes.wrapping_add(payload).wrapping_add(1);
    }
    bytes
}

pub fn clipped_counter(increments: &[u32], seed: u32, ceiling: u32) -> u32 {
    let mut count = seed;
    for &increment in increments {
        count = count.wrapping_add(increment).min(ceiling);
    }
    count
}

pub fn checked_min(samples: &[u32], seed: u32) -> u32 {
    let mut low = seed;
    for &value in samples {
        assert!(value != u32::MAX);
        low = low.min(value);
    }
    low
}

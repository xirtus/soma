pub fn reverse_low_bits(x: u32, n: u32) -> u32 {
    let mut out = 0u32;
    for i in 0..n.min(31) {
        if (x >> i) & 1 == 1 {
            out |= 1 << (n - 1 - i);
        }
    }
    out
}

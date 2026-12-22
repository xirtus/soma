pub fn digit_sum(n: u64, base: u32) -> u32 {
    let b = base as u64;
    let mut n = n;
    let mut s = 0u32;
    while n > 0 {
        s += (n % b) as u32 % 10;
        n /= b;
    }
    s
}

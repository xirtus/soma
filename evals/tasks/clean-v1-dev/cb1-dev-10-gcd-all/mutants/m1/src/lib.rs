pub fn gcd_all(xs: &[u64]) -> u64 {
    fn g(a: u64, b: u64) -> u64 {
        if b == 0 || a == 0 { a } else { g(b, a % b) }
    }
    xs.iter().fold(0, |acc, &x| g(acc, x))
}

pub fn collatz_steps(n: u64) -> Option<u32> {
    if n == 0 {
        return Some(0);
    }
    let mut n = n;
    let mut steps = 0u32;
    while n != 1 {
        n = if n % 2 == 0 { n / 2 } else { n.checked_mul(3)?.checked_add(1)? };
        steps += 1;
    }
    Some(steps)
}

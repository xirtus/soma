pub fn pascal_row(n: u32) -> Vec<u64> {
    let mut row = vec![1u64];
    for k in 0..n as u64 {
        let prev = *row.last().unwrap();
        row.push((prev as u128 * (n as u64 - k) as u128 / (k + 1) as u128) as u64);
    }
    row
}

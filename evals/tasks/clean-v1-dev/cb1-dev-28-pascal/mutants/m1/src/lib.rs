pub fn pascal_row(n: u32) -> Vec<u64> {
    let mut row = vec![1u64];
    for k in 0..n as u64 {
        let prev = *row.last().unwrap();
        row.push(((prev as f64) * ((n as u64 - k) as f64) / ((k + 1) as f64)).round() as u64);
    }
    row
}

pub fn transpose(m: &[Vec<i32>]) -> Vec<Vec<i32>> {
    if m.is_empty() || m[0].is_empty() {
        return Vec::new();
    }
    (0..m[0].len()).map(|j| m.iter().map(|row| row[row.len() - 1 - j]).collect()).collect()
}

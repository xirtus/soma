pub fn rotate_left(xs: &[i32], k: usize) -> Vec<i32> {
    if xs.is_empty() {
        return Vec::new();
    }
    let k = k % xs.len();
    let mut out = xs[xs.len() - k..].to_vec();
    out.extend_from_slice(&xs[..xs.len() - k]);
    out
}

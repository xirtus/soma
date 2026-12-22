pub fn rotate_left(xs: &[i32], k: usize) -> Vec<i32> {
    if xs.is_empty() {
        return Vec::new();
    }
    let k = k.min(xs.len());
    let mut out = xs[k..].to_vec();
    out.extend_from_slice(&xs[..k]);
    out
}

pub fn window_max(xs: &[i32], k: usize) -> Vec<i32> {
    if k == 0 || k > xs.len() {
        return Vec::new();
    }
    xs.windows(k).map(|w| *w.iter().max().unwrap()).collect()
}

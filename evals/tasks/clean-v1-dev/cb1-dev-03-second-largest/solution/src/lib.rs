pub fn second_largest(xs: &[i32]) -> Option<i32> {
    let mut v: Vec<i32> = xs.to_vec();
    v.sort();
    v.dedup();
    if v.len() < 2 {
        None
    } else {
        Some(v[v.len() - 2])
    }
}

pub fn floor_mean(xs: &[i64]) -> Option<i64> {
    if xs.is_empty() {
        return None;
    }
    let s: i128 = xs.iter().fold(0i64, |a, &x| a.wrapping_add(x)) as i128;
    Some(s.div_euclid(xs.len() as i128) as i64)
}

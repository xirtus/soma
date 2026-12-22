pub fn sum_fits(xs: &[i32]) -> Option<i32> {
    let s: i64 = xs.iter().map(|&x| x as i64).sum();
    i32::try_from(s).ok()
}

pub fn sum_fits(xs: &[i32]) -> Option<i32> {
    xs.iter().try_fold(0i32, |a, &x| a.checked_add(x))
}

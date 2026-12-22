pub fn dedup_first(xs: &[i32]) -> Vec<i32> {
    let mut seen = std::collections::HashSet::new();
    xs.iter().copied().filter(|x| { seen.insert(*x); true }).collect()
}

pub fn ranges(xs: &[i32]) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut i = 0;
    while i < xs.len() {
        let mut j = i;
        while j + 1 < xs.len() && xs[j] as i64 + 1 == xs[j + 1] as i64 {
            j += 1;
        }
        if j > i + 1 {
            parts.push(format!("{}-{}", xs[i], xs[j]));
        } else {
            parts.push(xs[i].to_string());
        }
        i = j + 1;
    }
    parts.join(",")
}

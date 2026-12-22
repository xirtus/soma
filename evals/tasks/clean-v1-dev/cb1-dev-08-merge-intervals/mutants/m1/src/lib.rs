pub fn merge(v: &[(i32, i32)]) -> Vec<(i32, i32)> {
    let mut v = v.to_vec();
    v.sort();
    let mut out: Vec<(i32, i32)> = Vec::new();
    for (s, e) in v {
        if let Some(last) = out.last_mut() {
            if s <= last.1 + 1 {
                if e > last.1 {
                    last.1 = e;
                }
                continue;
            }
        }
        out.push((s, e));
    }
    out
}

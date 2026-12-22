pub fn max_subarray(xs: &[i32]) -> Option<i64> {
    let mut best: Option<i64> = None;
    let mut cur: i64 = 0;
    for &x in xs {
        let x = x as i64;
        cur = if cur > 0 { cur + x } else { x };
        best = Some(match best { Some(b) if b >= cur => b, _ => cur.max(0) });
    }
    best
}

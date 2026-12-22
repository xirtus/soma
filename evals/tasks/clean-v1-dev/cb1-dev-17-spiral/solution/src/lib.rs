pub fn spiral(m: &[Vec<i32>]) -> Vec<i32> {
    let mut out = Vec::new();
    if m.is_empty() || m[0].is_empty() {
        return out;
    }
    let (mut top, mut bottom) = (0i64, m.len() as i64 - 1);
    let (mut left, mut right) = (0i64, m[0].len() as i64 - 1);
    while top <= bottom && left <= right {
        for j in left..=right {
            out.push(m[top as usize][j as usize]);
        }
        for i in top + 1..=bottom {
            out.push(m[i as usize][right as usize]);
        }
        if top < bottom {
            for j in (left..right).rev() {
                out.push(m[bottom as usize][j as usize]);
            }
        }
        if left < right {
            for i in (top + 1..bottom).rev() {
                out.push(m[i as usize][left as usize]);
            }
        }
        top += 1;
        bottom -= 1;
        left += 1;
        right -= 1;
    }
    out
}

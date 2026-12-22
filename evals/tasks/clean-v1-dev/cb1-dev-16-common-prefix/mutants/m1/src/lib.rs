pub fn common_prefix(ws: &[String]) -> String {
    if ws.is_empty() {
        return String::new();
    }
    let first: Vec<char> = ws[0].chars().collect();
    let mut n = first.len();
    for w in &ws[1..ws.len().max(2) - 1] {
        let k = w.chars().zip(first.iter()).take_while(|(a, b)| a == *b).count();
        if k < n {
            n = k;
        }
    }
    first[..n].iter().collect()
}

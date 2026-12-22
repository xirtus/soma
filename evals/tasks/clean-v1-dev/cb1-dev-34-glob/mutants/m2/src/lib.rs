pub fn glob_match(pat: &str, s: &str) -> bool {
    let p: Vec<char> = pat.chars().collect();
    let t: Vec<char> = s.bytes().map(|b| b as char).collect();
    let mut d = vec![vec![false; t.len() + 1]; p.len() + 1];
    d[0][0] = true;
    for i in 1..=p.len() {
        if p[i - 1] == '*' {
            d[i][0] = d[i - 1][0];
        }
        for j in 1..=t.len() {
            d[i][j] = match p[i - 1] {
                '*' => d[i - 1][j] || d[i][j - 1],
                '?' => d[i - 1][j - 1],
                c => c == t[j - 1] && d[i - 1][j - 1],
            };
        }
    }
    d[p.len()][t.len()]
}

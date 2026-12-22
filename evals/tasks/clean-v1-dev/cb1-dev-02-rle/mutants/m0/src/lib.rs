pub fn rle(s: &str) -> String {
    let cs: Vec<char> = s.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < cs.len() {
        let mut j = i;
        while j < cs.len() && cs[j] == cs[i] {
            j += 1;
        }
        out.push(cs[i]);
        if j - i > 1 { out.push_str(&(j - i).to_string()); }
        i = j;
    }
    out
}

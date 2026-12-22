pub fn parse_kv(s: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for seg in s.split(';') {
        if let Some(i) = seg.rfind('=') {
            let k = seg[..i].trim_matches(|c| c == ' ' || c == '\t');
            let v = seg[i + 1..].trim_matches(|c| c == ' ' || c == '\t');
            if !k.is_empty() {
                out.push((k.to_string(), v.to_string()));
            }
        }
    }
    out
}

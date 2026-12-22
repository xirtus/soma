pub fn top_word(s: &str) -> Option<(String, usize)> {
    use std::collections::BTreeMap;
    let mut m: BTreeMap<String, usize> = BTreeMap::new();
    for w in s.split(|c: char| !c.is_ascii_alphabetic()) {
        if !w.is_empty() {
            *m.entry(w.to_ascii_lowercase()).or_insert(0) += 1;
        }
    }
    let mut best: Option<(String, usize)> = None;
    for (w, c) in m {
        match &best {
            Some((_, bc)) if *bc >= c => {}
            _ => best = Some((w, c)),
        }
    }
    best
}

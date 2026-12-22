pub fn is_pal(s: &str) -> bool {
    let v: Vec<u8> = s.bytes().filter(|b| b.is_ascii_alphanumeric()).map(|b| b.to_ascii_lowercase()).collect();
    v.iter().eq(v.iter().rev())
}

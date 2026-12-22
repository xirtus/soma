pub fn is_pal(s: &str) -> bool {
    let v: Vec<u8> = s.bytes().filter(|b| b.is_ascii_alphanumeric()).collect();
    v.iter().eq(v.iter().rev())
}

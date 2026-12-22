pub fn group_bits(x: u32) -> String {
    let b = format!("{:b}", x);
    let n = b.len();
    let mut out = String::new();
    for (i, c) in b.chars().enumerate() {
        if i > 0 && (n - i) % 4 == 0 {
            out.push('_');
        }
        out.push(c);
    }
    out
}

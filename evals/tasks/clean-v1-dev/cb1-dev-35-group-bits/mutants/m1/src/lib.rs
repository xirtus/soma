pub fn group_bits(x: u32) -> String {
    let b = format!("{:b}", x);
    let n = b.len();
    let mut out = String::new();
    for (i, c) in b.chars().enumerate() {
        if (n - i) % 4 == 0 {
            out.push('_');
        }
        out.push(c);
    }
    out
}

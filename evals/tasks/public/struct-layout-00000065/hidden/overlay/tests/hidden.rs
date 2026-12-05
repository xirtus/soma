use recparse::{parse, Record, SIZE};

#[test]
fn size_is_right() {
    assert_eq!(SIZE, 24);
}

#[test]
fn sample_from_prompt() {
    let buf: [u8; 24] = [3, 58, 203, 72, 197, 191, 206, 82, 182, 193, 31, 184, 235, 171, 238, 123, 162, 163, 252, 69, 50, 133, 82, 111];
    assert_eq!(parse(&buf), Some(Record { seq: 232721844178767442, count: [0xb6, 0xc1, 0x1f, 0xb8, 0xeb, 0xab], rev: [0xee, 0x7b, 0xa2, 0xa3, 0xfc, 0x45], flags: 50 }));
}

#[test]
fn record_0() {
    let buf: [u8; 24] = [20, 240, 81, 87, 109, 93, 174, 163, 232, 49, 140, 170, 172, 210, 30, 244, 34, 8, 46, 80, 15, 208, 92, 107];
    assert_eq!(parse(&buf), Some(Record { seq: 1508795311107976867, count: [0xe8, 0x31, 0x8c, 0xaa, 0xac, 0xd2], rev: [0x1e, 0xf4, 0x22, 0x08, 0x2e, 0x50], flags: 15 }));
}

#[test]
fn record_1() {
    let buf: [u8; 24] = [88, 143, 195, 70, 125, 252, 242, 1, 232, 118, 215, 211, 146, 137, 208, 183, 16, 254, 115, 75, 169, 172, 200, 198];
    assert_eq!(parse(&buf), Some(Record { seq: 6381533904536138241, count: [0xe8, 0x76, 0xd7, 0xd3, 0x92, 0x89], rev: [0xd0, 0xb7, 0x10, 0xfe, 0x73, 0x4b], flags: -87 }));
}

#[test]
fn record_2() {
    let buf: [u8; 24] = [20, 129, 246, 51, 177, 166, 181, 67, 153, 149, 45, 47, 41, 71, 209, 37, 51, 162, 59, 63, 93, 144, 76, 67];
    assert_eq!(parse(&buf), Some(Record { seq: 1477732854638490947, count: [0x99, 0x95, 0x2d, 0x2f, 0x29, 0x47], rev: [0xd1, 0x25, 0x33, 0xa2, 0x3b, 0x3f], flags: 93 }));
}

#[test]
fn record_3() {
    let buf: [u8; 33] = [85, 219, 142, 99, 120, 178, 160, 59, 111, 22, 81, 36, 234, 77, 154, 106, 212, 207, 180, 76, 190, 189, 68, 205, 244, 14, 221, 180, 102, 170, 75, 16, 78];
    assert_eq!(parse(&buf), Some(Record { seq: 6186695071001387067, count: [0x6f, 0x16, 0x51, 0x24, 0xea, 0x4d], rev: [0x9a, 0x6a, 0xd4, 0xcf, 0xb4, 0x4c], flags: -66 }));
}

#[test]
fn short_buffer_is_none() {
    let buf = [0xa5u8; 24];
    assert_eq!(parse(&buf[..23]), None);
    assert_eq!(parse(&[]), None);
}

use recparse::{parse, Record, SIZE};

#[test]
fn size_is_right() {
    assert_eq!(SIZE, 32);
}

#[test]
fn sample_from_prompt() {
    let buf: [u8; 32] = [229, 65, 0, 58, 193, 90, 136, 100, 113, 227, 83, 16, 153, 57, 247, 130, 235, 115, 145, 136, 4, 104, 233, 227, 90, 14, 127, 155, 31, 16, 222, 176];
    assert_eq!(parse(&buf), Some(Record { base: 973095397, ident: -63, rev: 90, seq: 25736, limit: -7311, mode: 16422771884863615979, crc: [0x5a, 0x0e, 0x7f, 0x9b, 0x1f], owner: [0x10, 0xde] }));
}

#[test]
fn record_0() {
    let buf: [u8; 32] = [193, 125, 231, 167, 198, 3, 133, 230, 41, 170, 252, 22, 112, 160, 199, 175, 124, 68, 44, 140, 31, 118, 137, 253, 91, 115, 193, 251, 38, 217, 68, 164];
    assert_eq!(parse(&buf), Some(Record { base: -1478001215, ident: -58, rev: 3, seq: 59013, limit: -21975, mode: 18269263241272902780, crc: [0x5b, 0x73, 0xc1, 0xfb, 0x26], owner: [0xd9, 0x44] }));
}

#[test]
fn record_1() {
    let buf: [u8; 32] = [230, 234, 255, 211, 17, 154, 200, 175, 198, 206, 189, 49, 53, 71, 149, 126, 167, 229, 224, 195, 87, 83, 189, 227, 248, 46, 87, 49, 68, 149, 137, 49];
    assert_eq!(parse(&buf), Some(Record { base: -738202906, ident: 17, rev: 154, seq: 45000, limit: -12602, mode: 16410364253621511591, crc: [0xf8, 0x2e, 0x57, 0x31, 0x44], owner: [0x95, 0x89] }));
}

#[test]
fn record_2() {
    let buf: [u8; 32] = [36, 151, 65, 128, 57, 92, 10, 199, 199, 87, 165, 169, 46, 76, 59, 121, 214, 211, 112, 140, 124, 134, 37, 88, 27, 137, 126, 59, 191, 217, 41, 8];
    assert_eq!(parse(&buf), Some(Record { base: -2143185116, ident: 57, rev: 92, seq: 50954, limit: 22471, mode: 6351630718966223830, crc: [0x1b, 0x89, 0x7e, 0x3b, 0xbf], owner: [0xd9, 0x29] }));
}

#[test]
fn record_3() {
    let buf: [u8; 38] = [209, 217, 11, 58, 84, 103, 171, 158, 90, 170, 202, 184, 34, 52, 175, 136, 178, 40, 32, 86, 157, 83, 158, 57, 113, 233, 124, 252, 124, 37, 116, 27, 108, 97, 51, 112, 240, 167];
    assert_eq!(parse(&buf), Some(Record { base: 973855185, ident: 84, rev: 103, seq: 40619, limit: -21926, mode: 4151847841702095026, crc: [0x71, 0xe9, 0x7c, 0xfc, 0x7c], owner: [0x25, 0x74] }));
}

#[test]
fn short_buffer_is_none() {
    let buf = [0xa5u8; 32];
    assert_eq!(parse(&buf[..31]), None);
    assert_eq!(parse(&[]), None);
}

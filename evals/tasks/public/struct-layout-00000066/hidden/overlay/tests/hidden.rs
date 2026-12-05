use recparse::{parse, Record, SIZE};

#[test]
fn size_is_right() {
    assert_eq!(SIZE, 15);
}

#[test]
fn sample_from_prompt() {
    let buf: [u8; 15] = [71, 41, 44, 73, 137, 142, 49, 158, 120, 224, 2, 211, 140, 152, 209];
    assert_eq!(parse(&buf), Some(Record { level: 71, vendor: [0x29, 0x2c], offset: -30391, port: 10147457548515422606, addr: 53656 }));
}

#[test]
fn record_0() {
    let buf: [u8; 15] = [128, 113, 111, 63, 240, 123, 159, 224, 73, 194, 109, 142, 44, 17, 26];
    assert_eq!(parse(&buf), Some(Record { level: 128, vendor: [0x71, 0x6f], offset: -4033, port: 3210624265592283003, addr: 6673 }));
}

#[test]
fn record_1() {
    let buf: [u8; 15] = [69, 251, 5, 44, 111, 143, 156, 119, 107, 187, 246, 149, 162, 242, 84];
    assert_eq!(parse(&buf), Some(Record { level: 69, vendor: [0xfb, 0x05], offset: 28460, port: 11715541290496531599, addr: 21746 }));
}

#[test]
fn record_2() {
    let buf: [u8; 15] = [31, 128, 251, 184, 246, 101, 180, 14, 36, 217, 168, 70, 165, 61, 253];
    assert_eq!(parse(&buf), Some(Record { level: 31, vendor: [0x80, 0xfb], offset: -2376, port: 11909391915194168421, addr: 64829 }));
}

#[test]
fn record_3() {
    let buf: [u8; 16] = [36, 65, 25, 44, 113, 86, 253, 244, 247, 25, 234, 51, 7, 127, 133, 15];
    assert_eq!(parse(&buf), Some(Record { level: 36, vendor: [0x41, 0x19], offset: 28972, port: 519015779332848982, addr: 34175 }));
}

#[test]
fn short_buffer_is_none() {
    let buf = [0xa5u8; 15];
    assert_eq!(parse(&buf[..14]), None);
    assert_eq!(parse(&[]), None);
}

use framedec::{decode, Error};

#[test]
fn valid_0() {
    let buf: &[u8] = &[240, 251, 0, 4, 8, 216, 205, 190, 90];
    assert_eq!(decode(buf), Ok(&[8, 216, 205, 190][..]));
}

#[test]
fn valid_1() {
    let buf: &[u8] = &[240, 251, 0, 19, 146, 180, 127, 231, 49, 71, 153, 210, 69, 145, 228, 140, 76, 255, 242, 64, 111, 240, 104, 23];
    assert_eq!(decode(buf), Ok(&[146, 180, 127, 231, 49, 71, 153, 210, 69, 145, 228, 140, 76, 255, 242, 64, 111, 240, 104][..]));
}

#[test]
fn valid_2() {
    let buf: &[u8] = &[240, 251, 0, 18, 247, 150, 16, 107, 191, 117, 134, 25, 246, 251, 152, 113, 67, 48, 48, 27, 66, 84, 38];
    assert_eq!(decode(buf), Ok(&[247, 150, 16, 107, 191, 117, 134, 25, 246, 251, 152, 113, 67, 48, 48, 27, 66, 84][..]));
}

#[test]
fn valid_3() {
    let buf: &[u8] = &[240, 251, 0, 51, 118, 158, 209, 158, 242, 216, 239, 247, 135, 195, 137, 170, 173, 122, 32, 33, 87, 2, 89, 248, 186, 24, 80, 92, 4, 56, 27, 240, 209, 8, 176, 59, 249, 213, 187, 157, 99, 124, 8, 140, 242, 32, 20, 84, 233, 235, 219, 116, 111, 190, 116, 64];
    assert_eq!(decode(buf), Ok(&[118, 158, 209, 158, 242, 216, 239, 247, 135, 195, 137, 170, 173, 122, 32, 33, 87, 2, 89, 248, 186, 24, 80, 92, 4, 56, 27, 240, 209, 8, 176, 59, 249, 213, 187, 157, 99, 124, 8, 140, 242, 32, 20, 84, 233, 235, 219, 116, 111, 190, 116][..]));
}

#[test]
fn empty_payload() {
    let buf: &[u8] = &[240, 251, 0, 0, 235];
    assert_eq!(decode(buf), Ok(&[][..]));
}

#[test]
fn trailing_bytes_ignored() {
    let buf: &[u8] = &[240, 251, 0, 12, 162, 166, 191, 131, 226, 119, 52, 216, 169, 94, 52, 137, 170, 47, 22, 193, 93, 211];
    assert_eq!(decode(buf), Ok(&[162, 166, 191, 131, 226, 119, 52, 216, 169, 94, 52, 137][..]));
}

#[test]
fn short_header() {
    let buf: &[u8] = &[240, 251, 0];
    assert_eq!(decode(buf), Err(Error::Short));
}

#[test]
fn empty_buffer() {
    let buf: &[u8] = &[];
    assert_eq!(decode(buf), Err(Error::Short));
}

#[test]
fn truncated_payload() {
    let buf: &[u8] = &[240, 251, 0, 12, 162, 166, 191, 131, 226, 119, 52, 216, 169];
    assert_eq!(decode(buf), Err(Error::Short));
}

#[test]
fn truncated_checksum() {
    let buf: &[u8] = &[240, 251, 0, 12, 162, 166, 191, 131, 226, 119, 52, 216, 169, 94, 52, 137];
    assert_eq!(decode(buf), Err(Error::Short));
}

#[test]
fn bad_magic() {
    let buf: &[u8] = &[176, 251, 0, 12, 162, 166, 191, 131, 226, 119, 52, 216, 169, 94, 52, 137, 170];
    assert_eq!(decode(buf), Err(Error::BadMagic));
}

#[test]
fn corrupt_payload() {
    let buf: &[u8] = &[240, 251, 0, 12, 162, 166, 191, 131, 227, 119, 52, 216, 169, 94, 52, 137, 170];
    assert_eq!(decode(buf), Err(Error::BadChecksum));
}

#[test]
fn corrupt_checksum() {
    let buf: &[u8] = &[240, 251, 0, 12, 162, 166, 191, 131, 226, 119, 52, 216, 169, 94, 52, 137, 42];
    assert_eq!(decode(buf), Err(Error::BadChecksum));
}

#[test]
fn bad_magic_beats_short() {
    let buf: &[u8] = &[240, 250, 0, 12, 162, 166];
    assert_eq!(decode(buf), Err(Error::BadMagic));
}

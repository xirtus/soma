use framedec::{decode, Error};

#[test]
fn valid_0() {
    let buf: &[u8] = &[255, 56, 13, 171, 209, 209, 176, 52, 191, 246, 39, 133, 14];
    assert_eq!(decode(buf), Ok(&[171, 209, 209, 176, 52, 191, 246, 39, 133][..]));
}

#[test]
fn valid_1() {
    let buf: &[u8] = &[255, 56, 24, 209, 27, 105, 147, 218, 128, 30, 185, 52, 128, 189, 91, 165, 20, 70, 174, 178, 90, 130, 136, 251];
    assert_eq!(decode(buf), Ok(&[209, 27, 105, 147, 218, 128, 30, 185, 52, 128, 189, 91, 165, 20, 70, 174, 178, 90, 130, 136][..]));
}

#[test]
fn valid_2() {
    let buf: &[u8] = &[255, 56, 17, 157, 182, 34, 219, 6, 216, 41, 180, 151, 129, 127, 50, 217, 197];
    assert_eq!(decode(buf), Ok(&[157, 182, 34, 219, 6, 216, 41, 180, 151, 129, 127, 50, 217][..]));
}

#[test]
fn valid_3() {
    let buf: &[u8] = &[255, 56, 72, 81, 48, 83, 188, 221, 12, 76, 194, 248, 110, 94, 149, 67, 69, 233, 3, 219, 152, 67, 122, 215, 231, 210, 24, 202, 195, 51, 76, 174, 252, 164, 187, 183, 63, 62, 35, 51, 45, 149, 30, 184, 157, 81, 60, 89, 14, 83, 91, 112, 93, 186, 29, 67, 202, 216, 68, 58, 47, 139, 156, 220, 180, 136, 1, 151, 40, 121, 5, 252];
    assert_eq!(decode(buf), Ok(&[81, 48, 83, 188, 221, 12, 76, 194, 248, 110, 94, 149, 67, 69, 233, 3, 219, 152, 67, 122, 215, 231, 210, 24, 202, 195, 51, 76, 174, 252, 164, 187, 183, 63, 62, 35, 51, 45, 149, 30, 184, 157, 81, 60, 89, 14, 83, 91, 112, 93, 186, 29, 67, 202, 216, 68, 58, 47, 139, 156, 220, 180, 136, 1, 151, 40, 121, 5][..]));
}

#[test]
fn empty_payload() {
    let buf: &[u8] = &[255, 56, 4, 195];
    assert_eq!(decode(buf), Ok(&[][..]));
}

#[test]
fn trailing_bytes_ignored() {
    let buf: &[u8] = &[255, 56, 16, 46, 239, 30, 238, 26, 101, 13, 237, 173, 20, 16, 50, 226, 128, 180, 164, 87, 43];
    assert_eq!(decode(buf), Ok(&[46, 239, 30, 238, 26, 101, 13, 237, 173, 20, 16, 50][..]));
}

#[test]
fn short_header() {
    let buf: &[u8] = &[255, 56];
    assert_eq!(decode(buf), Err(Error::Short));
}

#[test]
fn empty_buffer() {
    let buf: &[u8] = &[];
    assert_eq!(decode(buf), Err(Error::Short));
}

#[test]
fn truncated_payload() {
    let buf: &[u8] = &[255, 56, 16, 46, 239, 30, 238, 26, 101, 13, 237, 173];
    assert_eq!(decode(buf), Err(Error::Short));
}

#[test]
fn truncated_checksum() {
    let buf: &[u8] = &[255, 56, 16, 46, 239, 30, 238, 26, 101, 13, 237, 173, 20, 16, 50];
    assert_eq!(decode(buf), Err(Error::Short));
}

#[test]
fn bad_magic() {
    let buf: &[u8] = &[191, 56, 16, 46, 239, 30, 238, 26, 101, 13, 237, 173, 20, 16, 50, 226];
    assert_eq!(decode(buf), Err(Error::BadMagic));
}

#[test]
fn corrupt_payload() {
    let buf: &[u8] = &[255, 56, 16, 46, 239, 30, 238, 27, 101, 13, 237, 173, 20, 16, 50, 226];
    assert_eq!(decode(buf), Err(Error::BadChecksum));
}

#[test]
fn corrupt_checksum() {
    let buf: &[u8] = &[255, 56, 16, 46, 239, 30, 238, 26, 101, 13, 237, 173, 20, 16, 50, 98];
    assert_eq!(decode(buf), Err(Error::BadChecksum));
}

#[test]
fn bad_magic_beats_short() {
    let buf: &[u8] = &[255, 57, 16, 46, 239];
    assert_eq!(decode(buf), Err(Error::BadMagic));
}

#[test]
fn impossible_length() {
    let buf: &[u8] = &[255, 56, 3, 250, 236, 19];
    assert_eq!(decode(buf), Err(Error::Short));
}

//! Parser for one on-disk record.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Record {
    pub base: i32,
    pub ident: i8,
    pub rev: u8,
    pub seq: u16,
    pub limit: i16,
    pub mode: u64,
    pub crc: [u8; 5],
    pub owner: [u8; 2],
}

/// Size of one record in bytes, including any padding.
pub const SIZE: usize = 32;

/// Parse the record at the start of `buf`. `None` if `buf` is shorter than `SIZE`.
/// Bytes after the record are ignored.
pub fn parse(buf: &[u8]) -> Option<Record> {
    if buf.len() < SIZE {
        return None;
    }
    Some(Record {
        base: i32::from_le_bytes(buf[0..4].try_into().unwrap()),
        ident: i8::from_le_bytes(buf[4..5].try_into().unwrap()),
        rev: u8::from_le_bytes(buf[5..6].try_into().unwrap()),
        seq: u16::from_le_bytes(buf[6..8].try_into().unwrap()),
        limit: i16::from_le_bytes(buf[8..10].try_into().unwrap()),
        mode: u64::from_le_bytes(buf[16..24].try_into().unwrap()),
        crc: buf[24..29].try_into().unwrap(),
        owner: buf[29..31].try_into().unwrap(),
    })
}

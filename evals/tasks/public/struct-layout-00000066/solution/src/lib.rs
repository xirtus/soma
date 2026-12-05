//! Parser for one on-disk record.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Record {
    pub level: u8,
    pub vendor: [u8; 2],
    pub offset: i16,
    pub port: u64,
    pub addr: u16,
}

/// Size of one record in bytes, including any padding.
pub const SIZE: usize = 15;

/// Parse the record at the start of `buf`. `None` if `buf` is shorter than `SIZE`.
/// Bytes after the record are ignored.
pub fn parse(buf: &[u8]) -> Option<Record> {
    if buf.len() < SIZE {
        return None;
    }
    Some(Record {
        level: u8::from_le_bytes(buf[0..1].try_into().unwrap()),
        vendor: buf[1..3].try_into().unwrap(),
        offset: i16::from_le_bytes(buf[3..5].try_into().unwrap()),
        port: u64::from_le_bytes(buf[5..13].try_into().unwrap()),
        addr: u16::from_le_bytes(buf[13..15].try_into().unwrap()),
    })
}

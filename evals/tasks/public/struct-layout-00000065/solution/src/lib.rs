//! Parser for one on-disk record.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Record {
    pub seq: u64,
    pub count: [u8; 6],
    pub rev: [u8; 6],
    pub flags: i8,
}

/// Size of one record in bytes, including any padding.
pub const SIZE: usize = 24;

/// Parse the record at the start of `buf`. `None` if `buf` is shorter than `SIZE`.
/// Bytes after the record are ignored.
pub fn parse(buf: &[u8]) -> Option<Record> {
    if buf.len() < SIZE {
        return None;
    }
    Some(Record {
        seq: u64::from_be_bytes(buf[0..8].try_into().unwrap()),
        count: buf[8..14].try_into().unwrap(),
        rev: buf[14..20].try_into().unwrap(),
        flags: i8::from_be_bytes(buf[20..21].try_into().unwrap()),
    })
}

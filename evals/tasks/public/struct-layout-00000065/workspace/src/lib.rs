//! Parser for one on-disk record.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Record {
    pub seq: u64,
    pub count: [u8; 6],
    pub rev: [u8; 6],
    pub flags: i8,
}

/// Size of one record in bytes, including any padding.
pub const SIZE: usize = 0; // TODO

/// Parse the record at the start of `buf`. `None` if `buf` is shorter than `SIZE`.
/// Bytes after the record are ignored.
pub fn parse(buf: &[u8]) -> Option<Record> {
    let _ = buf;
    todo!()
}

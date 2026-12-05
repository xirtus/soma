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
pub const SIZE: usize = 0; // TODO

/// Parse the record at the start of `buf`. `None` if `buf` is shorter than `SIZE`.
/// Bytes after the record are ignored.
pub fn parse(buf: &[u8]) -> Option<Record> {
    let _ = buf;
    todo!()
}

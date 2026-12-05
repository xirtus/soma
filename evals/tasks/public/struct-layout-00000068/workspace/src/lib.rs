//! Parser for one on-disk record.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Record {
    pub port: [u8; 5],
    pub crc: i8,
    pub ident: u64,
    pub state: u8,
    pub base: i32,
    pub stamp: [u8; 7],
    pub seq: u32,
    pub addr: u16,
    pub kind: i64,
}

/// Size of one record in bytes, including any padding.
pub const SIZE: usize = 0; // TODO

/// Parse the record at the start of `buf`. `None` if `buf` is shorter than `SIZE`.
/// Bytes after the record are ignored.
pub fn parse(buf: &[u8]) -> Option<Record> {
    let _ = buf;
    todo!()
}

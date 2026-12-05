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
pub const SIZE: usize = 0; // TODO

/// Parse the record at the start of `buf`. `None` if `buf` is shorter than `SIZE`.
/// Bytes after the record are ignored.
pub fn parse(buf: &[u8]) -> Option<Record> {
    let _ = buf;
    todo!()
}

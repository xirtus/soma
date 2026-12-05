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
pub const SIZE: usize = 48;

/// Parse the record at the start of `buf`. `None` if `buf` is shorter than `SIZE`.
/// Bytes after the record are ignored.
pub fn parse(buf: &[u8]) -> Option<Record> {
    if buf.len() < SIZE {
        return None;
    }
    Some(Record {
        port: buf[0..5].try_into().unwrap(),
        crc: i8::from_be_bytes(buf[5..6].try_into().unwrap()),
        ident: u64::from_be_bytes(buf[8..16].try_into().unwrap()),
        state: u8::from_be_bytes(buf[16..17].try_into().unwrap()),
        base: i32::from_be_bytes(buf[20..24].try_into().unwrap()),
        stamp: buf[24..31].try_into().unwrap(),
        seq: u32::from_be_bytes(buf[32..36].try_into().unwrap()),
        addr: u16::from_be_bytes(buf[36..38].try_into().unwrap()),
        kind: i64::from_be_bytes(buf[40..48].try_into().unwrap()),
    })
}

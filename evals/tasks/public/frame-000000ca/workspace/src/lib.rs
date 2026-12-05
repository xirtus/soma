//! Wire frame decoder.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// The buffer ends before the frame does (or the length field is impossibly small).
    Short,
    /// The first two bytes are not the magic.
    BadMagic,
    /// The frame is complete but its checksum is wrong.
    BadChecksum,
}

/// Decode the frame at the start of `buf` and return its payload.
pub fn decode(buf: &[u8]) -> Result<&[u8], Error> {
    let _ = buf;
    todo!()
}
